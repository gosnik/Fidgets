//! Carries the accepted state of one [`RobotWorld`] into a rebuilt one.

use std::collections::{HashMap, HashSet};

use super::*;
use crate::{robot_interval::CarriedInterval, world::BodyRecord};

type Manifold = [ContactRecord; MANIFOLD_CAPACITY];

/// Host copy of everything that stepping has changed.
pub(crate) struct Carried {
    pub settings: Settings,
    pub damping: f32,
    status: [u32; 2],
    bodies: Vec<BodyRecord>,
    manifolds: Vec<Manifold>,
    colliders: Vec<ColliderRecord>,
    joints: Vec<JointRecord>,
    /// Joint slot of the first constraint.
    first_constraint: usize,
    /// Empty when the world keeps no multipliers.
    history: Vec<HistoryRecord>,
    interval: Option<CarriedInterval>,
    submitted_steps: u32,
    timestep_ranges: Vec<(u32, f32)>,
}

/// New index of everything in the old world, or `None` where it has gone.
#[derive(Default)]
pub(crate) struct Moves {
    pub bodies: Vec<Option<usize>>,
    pub colliders: Vec<Option<usize>>,
    pub joints: Vec<Option<usize>>,
    pub constraints: Vec<Option<usize>>,
    /// Friction that every collider was built with.
    pub friction: Vec<f32>,
    /// New bodies whose pose was replaced. Their contacts start afresh.
    pub placed: HashSet<usize>,
}

impl Carried {
    pub(crate) fn body(&self, index: usize) -> Body {
        self.bodies[index].unpack()
    }

    /// Let a rejected world continue from its last accepted interval.
    pub(crate) fn clear_fault(&mut self) {
        self.status[0] = 0;
        self.submitted_steps = self.status[1];
        self.timestep_ranges.retain(|&(end, _)| end < self.status[1]);
        self.timestep_ranges.push((self.status[1], self.settings.dt));
    }
}

/// Write records to new places, joining neighbors into one transfer.
fn scatter<T: Pod>(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    first: usize,
    records: impl Iterator<Item = (usize, T)>,
) {
    let mut start = 0;
    let mut run: Vec<T> = Vec::new();
    let flush = |start: usize, run: &[T]| {
        if !run.is_empty() {
            let offset = (first + start * size_of::<T>()) as u64;
            queue.write_buffer(buffer, offset, bytemuck::cast_slice(run));
        }
    };
    for (index, record) in records {
        if index != start + run.len() {
            flush(start, &run);
            run.clear();
        }
        if run.is_empty() {
            start = index;
        }
        run.push(record);
    }
    flush(start, &run);
}

impl RobotWorld {
    fn read_ranges(&self, ranges: &[(&wgpu::Buffer, usize, usize)]) -> Result<Vec<Vec<u8>>, Error> {
        let size: usize = ranges.iter().map(|range| range.2).sum();
        let device = &self.context.base.device;
        if size as u64 > device.limits().max_buffer_size {
            return Err(Error::DeviceLimits);
        }
        let usage = Usage::MAP_READ | Usage::COPY_DST;
        let staging = allocate(device, "Fidgets world transfer", size as u64, usage);
        let mut commands = self.base.encoder();
        let mut end = 0;
        for &(buffer, offset, bytes) in ranges.iter().filter(|range| range.2 > 0) {
            commands.copy_buffer_to_buffer(buffer, offset as u64, &staging, end, bytes as u64);
            end += bytes as u64;
        }
        readback(&self.context.base, commands, &staging, size as u64, |mut bytes| {
            ranges.iter().map(|range| bytes.split_off(..range.2).unwrap_or_default().to_vec()).collect()
        })
    }

    pub(crate) fn export(&self) -> Result<Carried, Error> {
        self.require_closed_microstep_batch()?;
        let slots = self.joint_slots();
        let history = if self.extended { slots } else { 0 };
        let interval = self.interval.as_deref();
        let accepted = self.large.as_ref().map(|large| large.report_offsets()[0] as usize);
        let small_contacts =
            if accepted.is_some() { 0 } else { self.contact_slots as usize * CONTACT_BYTES };
        // A large world probably has about as many pairs as its last report.
        let guess = self.large.as_ref().map_or(0, |large| {
            (self.large_report_pairs * 5 / 4 + 64).min(large.pair_capacity)
        });
        let ranges = [
            (&self.base.status, 0, 8),
            (&self.base.bodies, 0, self.body_count * BODY_BYTES),
            (&self.collider_buffer, 0, (self.collider_bodies.len() + 1) * size_of::<ColliderRecord>()),
            (&self.joint_buffer, 0, slots * size_of::<JointRecord>()),
            (&self.scratch, 4 * self.history_word(), history * size_of::<HistoryRecord>()),
            (&self.scratch, accepted.unwrap_or(0), accepted.map_or(0, |_| 16)),
            (&self.observation_buffer, 0, small_contacts + guess * size_of::<Manifold>()),
            (
                interval.map_or(&self.scratch, Interval::state),
                0,
                interval.map_or(0, |_| REPORT_BYTES as usize),
            ),
        ];
        let mut data = self.read_ranges(&ranges)?;
        let [status, bodies, colliders, joints, history, accepted, contacts, report] = &mut data[..]
        else {
            unreachable!("one result per range")
        };
        let further = match records::<u32, 4>(accepted).next() {
            Some(pairs) if pairs as usize > guess => {
                let size = size_of::<Manifold>();
                let range = (guess * size, (pairs as usize - guess) * size);
                self.read_ranges(&[(&self.observation_buffer, range.0, range.1)])?.remove(0)
            }
            Some(pairs) => {
                contacts.truncate(pairs as usize * size_of::<Manifold>());
                Vec::new()
            }
            None => Vec::new(),
        };
        let manifolds = [&*contacts, &further]
            .into_iter()
            .flat_map(|bytes| records::<Manifold, { size_of::<Manifold>() }>(bytes))
            .filter(|manifold| manifold.iter().any(|contact| contact.ids[2] != 0))
            .collect();
        Ok(Carried {
            settings: self.base.settings(),
            damping: self.base.damping(),
            status: bytemuck::pod_read_unaligned(status),
            bodies: records::<BodyRecord, BODY_BYTES>(bodies).collect(),
            manifolds,
            colliders: records::<ColliderRecord, { size_of::<ColliderRecord>() }>(colliders)
                .skip(1)
                .collect(),
            joints: records::<JointRecord, { size_of::<JointRecord>() }>(joints).collect(),
            first_constraint: self.joints.len().max(1),
            history: records::<HistoryRecord, { size_of::<HistoryRecord>() }>(history).collect(),
            interval: interval.map(|interval| interval.carry(report)),
            submitted_steps: self.submitted_steps,
            timestep_ranges: self.timestep_ranges.clone(),
        })
    }

    /// Continue from another world's state. Call this before the first step.
    pub(crate) fn import(&mut self, old: &Carried, moves: &Moves) -> Result<(), Error> {
        let queue = self.context.base.queue.clone();
        let moved = |list: &[Option<usize>], index: usize| list.get(index).copied().flatten();
        queue.write_buffer(&self.base.status, 0, bytemuck::bytes_of(&old.status));
        self.base.count_steps(old.submitted_steps)?;
        self.submitted_steps = old.submitted_steps;
        self.timestep_ranges.clone_from(&old.timestep_ranges);

        let bodies = old.bodies.iter().zip(&moves.bodies);
        let bodies = bodies.filter_map(|(record, index)| {
            index.filter(|index| !moves.placed.contains(index)).map(|index| (index, *record))
        });
        scatter(&queue, &self.base.bodies, 0, bodies);

        for (record, index) in old.colliders.iter().zip(&moves.colliders) {
            let friction = record.half_friction[3];
            if let Some(index) = index.filter(|&index| moves.friction.get(index) != Some(&friction)) {
                let offset = (index + 1) * size_of::<ColliderRecord>()
                    + std::mem::offset_of!(ColliderRecord, half_friction)
                    + 3 * size_of::<f32>();
                queue.write_buffer(&self.collider_buffer, offset as u64, bytemuck::bytes_of(&friction));
            }
        }

        // Joints and constraints keep their drives, reference poses and fractures.
        let first_constraint = self.joints.len().max(1);
        let slot = |old_slot: usize| match old_slot.checked_sub(old.first_constraint) {
            Some(index) => moved(&moves.constraints, index).map(|index| first_constraint + index),
            None => moved(&moves.joints, old_slot),
        };
        let mut joints = Vec::new();
        for (old_slot, record) in old.joints.iter().enumerate() {
            let Some(new_slot) = slot(old_slot) else { continue };
            let ids = [record.ids[0], record.ids[1]].map(|id| {
                moved(&moves.bodies, id as usize).map_or(NONE, |body| body as u32)
            });
            let record = JointRecord { ids: [ids[0], ids[1], record.ids[2], record.ids[3]], ..*record };
            if let Some(joint) = self.joints.get_mut(new_slot) {
                joint.record = record;
            }
            joints.push((new_slot, record));
        }
        scatter(&queue, &self.joint_buffer, 0, joints.into_iter());
        if self.extended {
            let history = old.history.iter().enumerate();
            let history = history.filter_map(|(old_slot, record)| Some((slot(old_slot)?, *record)));
            scatter(&queue, &self.scratch, 4 * self.history_word(), history);
        }

        let mut manifolds = Vec::new();
        for manifold in &old.manifolds {
            let ids = [0, 1].map(|side| moved(&moves.colliders, manifold[0].ids[side] as usize));
            let [Some(a), Some(b)] = ids else { continue };
            let placed = |collider: usize| {
                self.collider_bodies[collider].is_some_and(|body| moves.placed.contains(&body))
            };
            if placed(a) || placed(b) {
                continue;
            }
            let mut manifold = *manifold;
            for contact in &mut manifold {
                contact.ids[0] = a as u32;
                contact.ids[1] = b as u32;
            }
            manifolds.push(([a, b], manifold));
        }
        if let Some(large) = &self.large {
            // The table lists every pair under its lower dynamic collider.
            let dynamic = |collider: usize| {
                self.collider_bodies[collider].is_some_and(|body| self.dynamic[body])
            };
            let mut listed: Vec<_> = manifolds
                .into_iter()
                .map(|([a, b], manifold)| {
                    let owned = if dynamic(a) { [a as u32, b as u32] } else { [b as u32, a as u32] };
                    (owned, manifold)
                })
                .collect();
            listed.sort_unstable_by_key(|(owned, _)| *owned);
            listed.truncate(large.pair_capacity);
            let owned: Vec<_> = listed.iter().map(|(owned, _)| *owned).collect();
            large.write_accepted(&queue, &self.scratch, &owned);
            let records: Vec<_> = listed.into_iter().map(|(_, manifold)| manifold).collect();
            if !records.is_empty() {
                queue.write_buffer(&self.observation_buffer, 0, bytemuck::cast_slice(&records));
            }
            self.large_report_pairs = records.len();
        } else if !manifolds.is_empty() {
            let slots: HashMap<_, _> =
                self.pairs.iter().enumerate().map(|(slot, pair)| (*pair, slot)).collect();
            let mut records: Vec<_> = manifolds
                .into_iter()
                .filter_map(|(ids, manifold)| {
                    slots.get(&ids.map(|id| id as u32)).map(|&slot| (slot, manifold))
                })
                .collect();
            records.sort_unstable_by_key(|(slot, _)| *slot);
            scatter(&queue, &self.observation_buffer, 0, records.into_iter());
        }
        if let Some(carried) = &old.interval {
            self.interval()?.restore(&queue, carried, &moves.bodies);
        }
        self.wake();
        Ok(())
    }
}
