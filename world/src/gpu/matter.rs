//! Sand, slime and soft bodies of a world on the GPU.
//!
//! The solver is that of [`crate::matter`], in matter.wgsl, soft.wgsl and
//! slime.wgsl.

use super::{
    Capacity, GpuBody, GpuWorld,
    solve::{Numbers, group, upload},
    world::{
        BODIES, CELLS, COMPANY, HULLS, LARGE_LIST, MEMBERS, MET, MOTIONS, PARAMS, PRESENT,
        Pipelines, SHAPES, STATES, STATUS, Stage, world_module,
    },
};
use crate::{
    Error, Grains, MatterHandle, Slime, Soft, Vec3,
    matter::{self, Element, Kind},
    solver::{Softness, StepSettings},
};
use bytemuck::{Pod, Zeroable};
use std::{collections::HashMap, ops::Range};
use wgpu::BufferUsages as Usage;

/// `Matter` in matter.wgsl.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct Params {
    gravity: [f32; 3],
    step: f32,
    soft: [f32; 4],
    pin_soft: [f32; 4],
    push_speed: f32,
    slack: f32,
    cell: f32,
    cell_mask: u32,
    points: u32,
    pieces: u32,
    pins: u32,
    flows: u32,
    block_mask: u32,
    cycles: u32,
    carry: f32,
    stress_carry: f32,
    mass: f32,
    fresh: u32,
    contacts: u32,
    elements: u32,
    reference: u32,
    // A vector of three starts at a multiple of 16 bytes.
    padding: [u32; 7],
}

pub(super) const PARAMS_SIZE: u64 = size_of::<Params>() as u64;

/// `Piece` in matter.wgsl, up to what belongs to the GPU.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct Piece {
    radius: f32,
    friction: f32,
    groups: u32,
    mask: u32,
    flags: u32,
    count: u32,
    cell: f32,
    shear: f32,
    lame: f32,
    flow: f32,
    damping: f32,
    point_mass: f32,
    volume: f32,
    density: f32,
    spare: [u32; 2],
}

pub(super) const PIECE: u64 = 128;
const PIECES: usize = 1024;
const SELFISH: u32 = 2;
const SLIME: u32 = 4;
/// `Piece::asleep` in matter.wgsl.
pub(super) const ASLEEP: u64 = 68;

/// `Element` in soft.wgsl.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct GpuElement {
    nodes: [u32; 4],
    rest: [[f32; 4]; 3],
    give: [f32; 3],
    soft: f32,
    turn: [f32; 4],
    stress: [f32; 3],
    soft_volume: f32,
    shear: [f32; 3],
    damping: f32,
}

/// `Flow` in slime.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Flow {
    affine: [[f32; 4]; 3],
    strain: [f32; 3],
    volume: f32,
    beside: [f32; 3],
    point: u32,
    off: [f32; 3],
    padding: u32,
}

impl Flow {
    fn rest(point: u32) -> Self {
        Self { strain: [1.0; 3], volume: 1.0, point, ..Self::zeroed() }
    }
}

/// `Pin` in matter.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct GpuPin {
    point: u32,
    body: u32,
    works: u32,
    padding: u32,
    anchor: [f32; 4],
    push: [f32; 4],
    arm: [f32; 4],
    center: [f32; 4],
}

/// `Head` in matter.wgsl.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct Head {
    start: u32,
    count: u32,
    crowd: u32,
    info: u32,
}

/// `Felt` in matter.wgsl, and where the loads are in it.
pub(super) const FELT: u64 = 80;
pub(super) const LOAD: usize = 48;

const NONE: u32 = u32::MAX;
const LINKS: u64 = 24;
const NEAR_SHAPES: u64 = 16;
const NEARBY_START: u64 = 16 + 4 * 60;
/// Share of the smallest radius that points may move until their neighbors are
/// sought again.
const SLACK: f32 = 0.5;

// The bindings of the matter shaders.
pub(super) const MATTER: u32 = 30;
const PIECE_LIST: u32 = 31;
const SPOTS: u32 = 32;
const SPEEDS: u32 = 33;
const KEPT: u32 = 34;
const NEXT: u32 = 35;
const LINK_LIST: u32 = 36;
const POINT_CELLS: u32 = 37;
const POINT_MEMBERS: u32 = 38;
const CONTACTS: u32 = 39;
pub(super) const OLD_CONTACTS: u32 = 40;
const HEADS: u32 = 41;
const NEARBY: u32 = 42;
const FELTS: u32 = 43;
const PACE: u32 = 44;
const SEARCH_SIZES: u32 = 45;
const PINS: u32 = 46;
const PULLS: u32 = 47;
const SOUGHT: u32 = 48;
const ELEMENTS: u32 = 49;
pub(super) const ELEMENT_ORDER: u32 = 50;
const FLOWS: u32 = 51;
const BLOCK_KEYS: u32 = 52;
const NODES: u32 = 53;
const CORNERS: u32 = 54;

macro_rules! stages {
    ($($name:ident: [$($binding:ident),*],)*) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy)]
        enum Name { $($name),* }
        /// The entry points, and which storage each uses.
        const STAGES: &[(&str, &[u32])] =
            &[$((stringify!($name), &[PARAMS, MATTER, $($binding),*])),*];
    };
}

stages! {
    start_points: [SPEEDS, SPOTS, KEPT, PIECE_LIST],
    find_runners: [SHAPES, STATES, NEARBY],
    seek_shapes: [SHAPES, STATES, CELLS, MEMBERS, LARGE_LIST, STATUS, KEPT, NEARBY],
    keep_touches: [SHAPES, KEPT, HEADS, NEARBY, PIECE_LIST, CONTACTS, OLD_CONTACTS],
    stir_bodies: [SHAPES, COMPANY, KEPT, HEADS, PIECE_LIST, CONTACTS],
    stir_pinned: [SHAPES, COMPANY, HEADS, PIECE_LIST, PINS],
    wake_touched: [SHAPES, STATES, COMPANY, KEPT, HEADS, PIECE_LIST, CONTACTS],
    wake_pinned: [SHAPES, STATES, COMPANY, HEADS, PIECE_LIST, PINS],
    settle_pieces: [STATUS, NEARBY, PIECE_LIST],
    rest_pieces: [PIECE_LIST],
    begin_points: [SPEEDS, SPOTS, KEPT, PIECE_LIST, SOUGHT, PACE],
    decide_search: [STATUS, PACE, SEARCH_SIZES],
    clear_cells: [POINT_CELLS],
    count_points: [SPEEDS, SPOTS, SOUGHT, POINT_CELLS],
    note_points: [SPOTS, SOUGHT],
    sort_points: [SPEEDS, SPOTS, POINT_CELLS, POINT_MEMBERS],
    find_links: [STATUS, SPEEDS, KEPT, PIECE_LIST, LINK_LIST, POINT_CELLS, POINT_MEMBERS],
    ready_bodies: [SHAPES, STATES, MOTIONS, FELTS],
    push_bodies: [SHAPES, BODIES, MOTIONS, FELTS, MET],
    look_at_bodies: [SHAPES, STATES, MOTIONS, SPEEDS, KEPT, CONTACTS, HEADS, FELTS],
    look_at_points: [SPEEDS, KEPT, PIECE_LIST, LINK_LIST, HEADS],
    warm_points: [SPEEDS, KEPT, NEXT, LINK_LIST, CONTACTS, HEADS, FELTS],
    solve_links: [SPEEDS, SPOTS, KEPT, NEXT, LINK_LIST, HEADS, PIECE_LIST],
    copy_speeds: [SPEEDS, NEXT],
    solve_touches: [BODIES, MOTIONS, SPEEDS, KEPT, NEXT, CONTACTS, HEADS, FELTS],
    take_speeds: [SPEEDS, KEPT, NEXT],
    advance_points: [SPEEDS, SPOTS, KEPT, NEXT],
    ready_pins: [STATES, PINS],
    count_pins: [KEPT, HEADS, FELTS, PINS],
    warm_pins: [BODIES, MOTIONS, SPOTS, SPEEDS, FELTS, PINS, PULLS],
    solve_pins: [BODIES, MOTIONS, SPOTS, SPEEDS, NEXT, HEADS, FELTS, PINS],
    pass_on: [MOTIONS, SPOTS, FELTS, PINS, PULLS],
    carry_links: [LINK_LIST],
    finish_points: [STATUS, SPEEDS, SPOTS, KEPT, LINK_LIST, HEADS, PIECE_LIST, SOUGHT],
    warm_elements: [SPEEDS, PIECE_LIST, PULLS, ELEMENTS, ELEMENT_ORDER],
    solve_elements: [SPEEDS, SPOTS, PIECE_LIST, PULLS, ELEMENTS, ELEMENT_ORDER],
    follow_elements: [SPEEDS, SPOTS, KEPT, NEXT],
    damp_elements: [SPEEDS, PIECE_LIST, PULLS, ELEMENTS, ELEMENT_ORDER],
    carry_elements: [ELEMENTS],
    clear_nodes: [BLOCK_KEYS, NODES],
    clear_blocks: [BLOCK_KEYS],
    mark_blocks: [STATUS, SPEEDS, SPOTS, PIECE_LIST, FLOWS, BLOCK_KEYS, CORNERS],
    measure_flows: [SPEEDS, PIECE_LIST, FLOWS],
    plan_flows: [STATUS, PIECE_LIST],
    fill_grid: [SPEEDS, SPOTS, PIECE_LIST, FLOWS, NODES, CORNERS],
    read_grid: [SPEEDS, SPOTS, PIECE_LIST, FLOWS, NODES, CORNERS],
    advance_flows: [SPEEDS, SPOTS, NEXT, PIECE_LIST, FLOWS],
}

/// Those that look at shapes also know hulls.
fn sees_hulls(name: &str) -> bool {
    matches!(name, "seek_shapes" | "look_at_bodies")
}

/// The pipelines of all worlds with matter.
pub(crate) struct Stages(Vec<Stage>);

impl Stages {
    pub fn new(device: &wgpu::Device, numbers: &Numbers) -> Self {
        let shaders = concat!(
            include_str!("hulls.wgsl"),
            include_str!("matter.wgsl"),
            include_str!("soft.wgsl"),
            include_str!("slime.wgsl")
        );
        let module = world_module(device, shaders);
        let make = |stages: &'static [(&str, &[u32])]| -> Vec<Stage> {
            let stage = |&(name, bindings): &(&str, &'static [u32])| {
                Stage::new(device, numbers, &module, name, bindings, sees_hulls(name))
            };
            stages.iter().map(stage).collect()
        };
        #[cfg(target_family = "wasm")]
        return Self(make(STAGES));
        #[cfg(not(target_family = "wasm"))]
        std::thread::scope(|threads| {
            let parts = STAGES.chunks(8).map(|part| threads.spawn(move || make(part)));
            let parts: Vec<_> = parts.collect();
            let done = parts.into_iter().flat_map(|part| {
                part.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            });
            Self(done.collect())
        })
    }
}

/// Places in a buffer that are handed out in runs.
#[derive(Clone, Debug, Default)]
struct Room {
    /// Sorted, and none touches the next one.
    free: Vec<Range<u32>>,
    end: u32,
}

impl Room {
    fn take(&mut self, count: u32, most: u32) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        if let Some(at) = self.free.iter().position(|free| free.len() >= count as usize) {
            let first = self.free[at].start;
            self.free[at].start += count;
            if self.free[at].is_empty() {
                self.free.remove(at);
            }
            return Some(first);
        }
        let first = self.end;
        self.end = first.checked_add(count).filter(|&end| end <= most)?;
        Some(first)
    }

    fn give_back(&mut self, range: Range<u32>) {
        if range.is_empty() {
            return;
        }
        let at = self.free.partition_point(|free| free.start < range.start);
        self.free.insert(at, range);
        for at in [at + 1, at] {
            if at > 0 && at < self.free.len() && self.free[at - 1].end == self.free[at].start {
                self.free[at - 1].end = self.free[at].end;
                self.free.remove(at);
            }
        }
        if self.free.last().is_some_and(|free| free.end == self.end) {
            self.end = self.free.pop().map_or(self.end, |free| free.start);
        }
    }
}

struct Entry {
    generation: u32,
    /// None once it is gone.
    kind: Option<Kind>,
    points: Range<u32>,
    flows: Range<u32>,
    elements: Range<u32>,
    masses: Vec<f32>,
    slime: Option<Slime>,
}

/// A pin that holds a point of a piece to a body, or to the world.
#[derive(Clone, Copy, Debug)]
struct PinEntry {
    piece: u32,
    point: u32,
    body: Option<u32>,
    /// Seen from the center of mass.
    anchor: Vec3,
}

pub(crate) struct GpuMatter {
    buffers: HashMap<u32, wgpu::Buffer>,
    contacts: [wgpu::Buffer; 2],
    /// The bind groups for both turns, unless they have to be made again.
    groups: Option<[Vec<wgpu::BindGroup>; 2]>,
    sums: [wgpu::BindGroup; 2],
    /// Tells the stages of a search whether there is one.
    search_number: wgpu::BindGroup,
    no_hulls: wgpu::Texture,
    /// New points, whose place in the buffers may still name what touched
    /// others, and those that the next step clears.
    forgotten: Vec<Range<u32>>,
    cleared: Vec<Range<u32>>,
    entries: Vec<Entry>,
    points: Room,
    flows: Room,
    elements: Room,
    /// The nodes of every element, none of them if it is gone.
    nodes: Vec<Vec<u32>>,
    recolor: bool,
    /// A dynamic uniform for every color, and how many elements each has.
    colors: Option<wgpu::BindGroup>,
    color_sizes: Vec<u32>,
    pins: Vec<Option<PinEntry>>,
    damped: bool,
    params: Params,
    cycles: u32,
    fresh: u32,
}

/// How many elements of a color share a dispatch, at most.
const GROUP: u32 = 64;

impl GpuMatter {
    fn new(world: &GpuWorld) -> Result<Self, Error> {
        let (device, capacity) = (&world.device, world.capacity());
        let limits = device.limits();
        let largest = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let points = u64::from(capacity.points);
        let slime = u64::from(capacity.slime.max(1));
        let elements = u64::from(capacity.elements.max(1));
        let blocks = (slime / 4).next_power_of_two().clamp(256, 32_768);
        if points == 0 {
            return Err(Error::InvalidInput("the GPU world was made without room for matter"));
        }
        let needed = [points * LINKS * 16, elements * 128, slime * 96, blocks * 1024];
        if needed.into_iter().max() > Some(largest) || points > 1 << 22 || elements > 1 << 26 {
            return Err(Error::InvalidInput("a GPU world with this much matter is not supported"));
        }
        let buffer = |size: u64, usage: Usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Fidgets matter"),
                size: size.next_multiple_of(16),
                usage: usage | Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let plain = |size: u64| buffer(size, Usage::empty());
        let cells = points.next_power_of_two().max(256);
        let contacts = 2 * points + 1024;
        let bodies = u64::from(capacity.bodies);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fidgets matter"),
            size: PARAMS_SIZE,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let buffers: HashMap<u32, wgpu::Buffer> = [
            (MATTER, params),
            (PIECE_LIST, plain(PIECES as u64 * PIECE)),
            (SPOTS, buffer(points * 16, Usage::VERTEX)),
            (SPEEDS, buffer(points * 16, Usage::VERTEX)),
            (KEPT, plain(points * 16)),
            (NEXT, plain(points * 16)),
            (LINK_LIST, plain(points * LINKS * 16)),
            (POINT_CELLS, plain(cells * 4)),
            (POINT_MEMBERS, plain(points * 16)),
            (HEADS, plain(points * 16)),
            (NEARBY, plain(NEARBY_START + points * NEAR_SHAPES * 4)),
            (FELTS, plain(bodies * FELT)),
            (PACE, plain(16)),
            (SEARCH_SIZES, buffer(64, Usage::INDIRECT | Usage::UNIFORM)),
            (PINS, plain(u64::from(capacity.pins.max(1)) * size_of::<GpuPin>() as u64)),
            (PULLS, plain(points * 16)),
            (SOUGHT, plain(points * 16)),
            (ELEMENTS, plain(elements * 128)),
            (ELEMENT_ORDER, plain(elements * 4)),
            (FLOWS, plain(slime * 96)),
            (BLOCK_KEYS, plain(blocks * 4)),
            (NODES, plain(blocks * 1024)),
            (CORNERS, plain(slime * 32)),
        ]
        .into();
        let middle = plain(cells.div_ceil(256).max(256) * 4);
        let top = plain(256 * 4);
        let layout = &world.pipelines().scan_layout;
        let cell_buffer = &buffers[&POINT_CELLS];
        let search_number = world.pipelines().numbers.like(device, &buffers[&SEARCH_SIZES]);
        let sums = [
            group(device, layout, &[(0, cell_buffer), (1, &middle)]),
            group(device, layout, &[(0, &middle), (1, &top)]),
        ];
        let no_hulls = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Fidgets no hulls"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Ok(Self {
            contacts: [(); 2].map(|()| plain(contacts * 48)),
            buffers,
            groups: None,
            sums,
            search_number,
            no_hulls,
            forgotten: Vec::new(),
            cleared: Vec::new(),
            entries: Vec::new(),
            points: Room::default(),
            flows: Room::default(),
            elements: Room::default(),
            nodes: Vec::new(),
            recolor: false,
            colors: None,
            color_sizes: Vec::new(),
            pins: Vec::new(),
            damped: false,
            params: Params {
                cell_mask: cells as u32 - 1,
                block_mask: blocks as u32 - 1,
                contacts: contacts as u32,
                ..Params::default()
            },
            cycles: 1,
            fresh: 3,
        })
    }

    fn piece(&self, handle: MatterHandle) -> Result<&Entry, Error> {
        self.entries
            .get(handle.slot as usize)
            .filter(|entry| entry.generation == handle.generation && entry.kind.is_some())
            .ok_or(Error::Stale)
    }

    /// Shapes changed their texture.
    pub fn forget_groups(&mut self) {
        self.groups = None;
    }

    /// Everything may have moved.
    pub fn wake(&mut self) {
        self.fresh |= 2;
    }

    /// Forget pins to a body that is gone.
    pub fn forget(&mut self, queue: &wgpu::Queue, body: u32) {
        for at in 0..self.pins.len() {
            if self.pins[at].is_some_and(|pin| pin.body == Some(body)) {
                self.drop_pin(queue, at);
            }
        }
        self.wake();
    }

    fn write<T: Pod>(&self, queue: &wgpu::Queue, number: u32, first: u32, values: &[T]) {
        let at = u64::from(first) * size_of::<T>() as u64;
        queue.write_buffer(&self.buffers[&number], at, bytemuck::cast_slice(values));
    }

    fn write_head(&self, queue: &wgpu::Queue, piece: u32, point: u32, body: Option<u32>) {
        let info = piece | body.map_or(0, |body| body + 1) << 10;
        let at = u64::from(point) * 16 + std::mem::offset_of!(Head, info) as u64;
        queue.write_buffer(&self.buffers[&HEADS], at, bytemuck::bytes_of(&info));
    }

    fn drop_pin(&mut self, queue: &wgpu::Queue, at: usize) {
        let Some(pin) = self.pins[at].take() else { return };
        let gone = GpuPin { point: NONE, ..GpuPin::zeroed() };
        self.write(queue, PINS, at as u32, &[gone]);
        let entry = &self.entries[pin.piece as usize];
        let point = entry.points.start + pin.point;
        self.write_head(queue, pin.piece, point, None);
        let weight = entry.masses[pin.point as usize].recip();
        self.write(queue, PULLS, point, &[[0.0, 0.0, 0.0, weight]]);
    }

    fn add(
        &mut self,
        world: &GpuWorld,
        kind: Kind,
        places: &[Vec3],
        masses: Vec<f32>,
        slime: Option<Slime>,
        soft: Option<&Soft>,
    ) -> Result<MatterHandle, Error> {
        matter::check(&kind, places, &masses)?;
        let full = Err(Error::InvalidInput("the GPU world has no room for this much matter"));
        let (queue, capacity) = (&world.queue, *world.capacity());
        let gone = self.entries.iter().position(|entry| entry.kind.is_none());
        let slot = gone.unwrap_or(self.entries.len());
        if slot >= PIECES {
            return full;
        }
        let count = places.len() as u32;
        let slimy = if slime.is_some() { count } else { 0 };
        let parts = soft.map_or(0, |soft| (soft.tetrahedra.len() + soft.springs.len()) as u32);
        let ends = [self.points.end, self.flows.end, self.elements.end];
        let first = self.points.take(count, capacity.points);
        let first_flow = first.and_then(|_| self.flows.take(slimy, capacity.slime));
        let first_element = first_flow.and_then(|_| self.elements.take(parts, capacity.elements));
        let (Some(first), Some(first_flow), Some(first_element)) =
            (first, first_flow, first_element)
        else {
            // Whatever was taken was taken from one of these.
            if let Some(first) = first {
                self.points.give_back(first..first + count);
            } else {
                self.points.end = ends[0];
            }
            if let Some(first) = first_flow {
                self.flows.give_back(first..first + slimy);
            } else {
                self.flows.end = ends[1];
            }
            self.elements.end = ends[2];
            return full;
        };
        let generation = gone.map_or(0, |slot| self.entries[slot].generation);
        let points = first..first + count;
        let entry = Entry {
            generation,
            kind: Some(kind),
            points: points.clone(),
            flows: first_flow..first_flow + slimy,
            elements: first_element..first_element + parts,
            masses,
            slime,
        };
        let piece = Piece {
            radius: kind.radius,
            friction: kind.friction,
            groups: kind.filter.groups,
            mask: kind.filter.mask,
            flags: PRESENT
                | if kind.selfish { SELFISH } else { 0 }
                | if slime.is_some() { SLIME } else { 0 },
            count,
            ..Piece::default()
        };
        let piece = slime.map_or(piece, |slime| Piece {
            cell: 2.0 * slime.spacing,
            shear: slime.shear,
            lame: slime.bulk - 2.0 / 3.0 * slime.shear,
            flow: slime.flow,
            damping: slime.damping,
            point_mass: slime.mass(),
            volume: slime.spacing.powi(3),
            density: slime.density,
            ..piece
        });
        // What belongs to the GPU starts at zero.
        let live = [0u32; 16];
        let at = slot as u64 * PIECE;
        queue.write_buffer(&self.buffers[&PIECE_LIST], at, bytemuck::bytes_of(&piece));
        queue.write_buffer(&self.buffers[&PIECE_LIST], at + 64, bytemuck::cast_slice(&live));
        let weights: Vec<f32> = entry.masses.iter().map(|mass| mass.recip()).collect();
        let with_weight = |place: Vec3, weight: &f32| place.extend(*weight).to_array();
        let spots: Vec<[f32; 4]> = places
            .iter()
            .zip(&weights)
            .map(|(&place, weight)| with_weight(place, weight))
            .collect();
        let empty: Vec<[f32; 4]> =
            weights.iter().map(|weight| with_weight(Vec3::ZERO, weight)).collect();
        self.write(queue, SPOTS, first, &spots);
        self.write(queue, NEXT, first, &empty);
        self.write(queue, PULLS, first, &empty);
        self.write(queue, SPEEDS, first, &vec![[0.0, 0.0, 0.0, slot as f32]; places.len()]);
        let head = Head { start: 0, count: 0, crowd: 0, info: slot as u32 };
        self.write(queue, HEADS, first, &vec![head; places.len()]);
        self.forgotten.push(points.clone());
        let flows: Vec<Flow> = points.take(slimy as usize).map(Flow::rest).collect();
        self.write(queue, FLOWS, first_flow, &flows);
        if let Some(soft) = soft {
            let elements = Element::all(soft, &entry.masses, first);
            self.damped |= soft.damping > 0.0 && !elements.is_empty();
            let list: Vec<GpuElement> = elements.iter().map(GpuElement::new).collect();
            self.write(queue, ELEMENTS, first_element, &list);
            self.nodes.resize(self.elements.end.max(self.nodes.len() as u32) as usize, Vec::new());
            for (at, (element, _)) in (first_element as usize..).zip(&elements) {
                self.nodes[at] = element.nodes().to_vec();
            }
            self.recolor = true;
        }
        if gone.is_some() {
            self.entries[slot] = entry;
        } else {
            self.entries.push(entry);
        }
        self.fresh |= 1;
        Ok(MatterHandle { slot: slot as u32, generation })
    }

    fn remove(&mut self, queue: &wgpu::Queue, handle: MatterHandle) -> Result<(), Error> {
        self.piece(handle)?;
        for at in 0..self.pins.len() {
            if self.pins[at].is_some_and(|pin| pin.piece == handle.slot) {
                self.drop_pin(queue, at);
            }
        }
        let entry = &mut self.entries[handle.slot as usize];
        entry.kind = None;
        entry.generation = entry.generation.wrapping_add(1);
        entry.masses = Vec::new();
        let (points, flows, elements) =
            (entry.points.clone(), entry.flows.clone(), entry.elements.clone());
        self.write(queue, SPEEDS, points.start, &vec![[0.0f32, 0.0, 0.0, -1.0]; points.len()]);
        self.write(queue, FLOWS, flows.start, &vec![Flow::rest(NONE); flows.len()]);
        let at = u64::from(handle.slot) * PIECE;
        queue.write_buffer(&self.buffers[&PIECE_LIST], at, bytemuck::bytes_of(&Piece::default()));
        for at in elements.clone() {
            self.nodes[at as usize].clear();
        }
        self.recolor |= !elements.is_empty();
        self.points.give_back(points);
        self.flows.give_back(flows);
        self.elements.give_back(elements);
        // What lay on it falls.
        self.fresh = 3;
        Ok(())
    }

    /// Elements of a color share no point.
    fn color(&mut self, world: &GpuWorld) {
        self.recolor = false;
        let mut used = vec![0u128; self.points.end as usize];
        let mut colors: Vec<Vec<u32>> = Vec::new();
        // Whatever finds no color in 128 is a group of its own.
        let mut late = Vec::new();
        for (at, nodes) in (0..).zip(&self.nodes).filter(|(_, nodes)| !nodes.is_empty()) {
            let taken = nodes.iter().fold(0, |bits, &node| bits | used[node as usize]);
            let color = taken.trailing_ones() as usize;
            if color >= 128 {
                late.push(vec![at]);
                continue;
            }
            nodes.iter().for_each(|&node| used[node as usize] |= 1 << color);
            if colors.len() <= color {
                colors.resize(color + 1, Vec::new());
            }
            colors[color].push(at);
        }
        colors.append(&mut late);
        let order: Vec<u32> = colors.iter().flatten().copied().collect();
        self.write(&world.queue, ELEMENT_ORDER, 0, &order);
        self.color_sizes = colors.iter().map(|color| color.len() as u32).collect();
        let stride = world.pipelines().numbers.stride as usize / 4;
        let mut numbers = vec![0u32; colors.len().max(1) * stride];
        let mut first = 0;
        for (at, &count) in self.color_sizes.iter().enumerate() {
            numbers[at * stride..at * stride + 2].copy_from_slice(&[first, count]);
            first += count;
        }
        let uniform = upload(&world.device, bytemuck::cast_slice(&numbers), Usage::UNIFORM);
        self.colors = Some(world.pipelines().numbers.like(&world.device, &uniform));
    }

    /// Get ready for a step, before its commands. False if there is nothing to
    /// do.
    pub fn prepare(&mut self, world: &GpuWorld, settings: &StepSettings) -> bool {
        let present = || self.entries.iter().filter(|entry| entry.kind.is_some());
        let Some(first) = present().next() else { return false };
        let reference = first.points.start;
        self.cleared = std::mem::take(&mut self.forgotten);
        let radii = || present().filter_map(|entry| entry.kind).map(|kind| kind.radius);
        let largest = radii().fold(0.0, f32::max);
        let slack = SLACK * radii().fold(f32::INFINITY, f32::min);
        let step = settings.substep;
        let cycles = present().filter_map(|entry| entry.slime);
        let cycles = cycles
            .map(|slime| 1.5 * step * slime.wave_speed() / (0.3 * 2.0 * slime.spacing))
            .fold(1.0, f32::max);
        // What the last status asked for, and some more.
        let asked = (1.25 * world.status().0.cycles as f32).ceil();
        self.cycles = cycles.ceil().max(asked).min(64.0) as u32;
        let soft = |soft: Softness| [soft.rate, soft.mass, soft.impulse, 0.0];
        self.params = Params {
            gravity: world.settings().gravity.to_array(),
            step,
            soft: soft(settings.contact),
            pin_soft: soft(settings.joint),
            push_speed: settings.push_speed,
            slack,
            cell: 2.0 * (largest + slack),
            points: self.points.end,
            pieces: self.entries.len() as u32,
            pins: self.pins.len() as u32,
            flows: self.flows.end,
            cycles: self.cycles,
            carry: settings.carry,
            stress_carry: settings.carry * settings.carry,
            mass: present().flat_map(|entry| &entry.masses).sum(),
            fresh: std::mem::take(&mut self.fresh),
            elements: self.elements.end,
            reference,
            ..self.params
        };
        let bytes = bytemuck::bytes_of(&self.params);
        world.queue.write_buffer(&self.buffers[&MATTER], 0, bytes);
        if self.recolor {
            self.color(world);
        }
        if self.groups.is_none() {
            self.groups = Some([0, 1].map(|now| self.bind(world, now)));
        }
        true
    }

    fn bind(&self, world: &GpuWorld, now: usize) -> Vec<wgpu::BindGroup> {
        let texture = world.hull_texture().unwrap_or(&self.no_hulls);
        let view = texture.create_view(&Default::default());
        let others = world.shared_buffers(now);
        let stages = &world.pipelines().with_matter().0;
        let bind = |(stage, (name, _)): (&Stage, &(&str, &[u32]))| {
            let find = |number: u32| match number {
                CONTACTS => &self.contacts[now],
                OLD_CONTACTS => &self.contacts[1 - now],
                _ => self.buffers.get(&number).unwrap_or_else(|| {
                    let found = others.iter().find(|(other, _)| *other == number);
                    &found.expect("every binding has a buffer").1
                }),
            };
            let mut entries: Vec<_> = stage
                .bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: find(binding).as_entire_binding(),
                })
                .collect();
            if sees_hulls(name) {
                let resource = wgpu::BindingResource::TextureView(&view);
                entries.push(wgpu::BindGroupEntry { binding: HULLS, resource });
            }
            world.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Fidgets matter"),
                layout: &stage.layout,
                entries: &entries,
            })
        };
        stages.iter().zip(STAGES).map(bind).collect()
    }

    /// Buffers to clear before the step.
    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.buffers[&NEARBY], 0, Some(16));
        for points in self.cleared.iter().filter(|points| !points.is_empty()) {
            let at = u64::from(points.start) * LINKS * 16;
            let size = points.len() as u64 * LINKS * 16;
            encoder.clear_buffer(&self.buffers[&LINK_LIST], at, Some(size));
        }
    }

    /// The commands of a step.
    pub fn work<'a>(&'a self, world: &'a GpuWorld, bodies: u32) -> Work<'a> {
        let groups = self.groups.as_ref().expect("the step was prepared");
        let radii = self.entries.iter().filter_map(|entry| entry.kind);
        let lonely = radii.clone().count() <= 1 && !radii.clone().any(|kind| kind.selfish);
        Work {
            matter: self,
            pipelines: world.pipelines(),
            groups: &groups[(world.steps() % 2) as usize],
            bodies,
            linked: !lonely,
            pinned: self.pins.iter().any(Option::is_some),
        }
    }

    pub fn spots(&self) -> &wgpu::Buffer {
        &self.buffers[&SPOTS]
    }

    pub fn for_reading(&self) -> PointBuffers<'_> {
        PointBuffers {
            spots: &self.buffers[&SPOTS],
            speeds: &self.buffers[&SPEEDS],
            pieces: &self.buffers[&PIECE_LIST],
            felts: &self.buffers[&FELTS],
            points: self.points.end,
            count: self.entries.len() as u32,
        }
    }

    /// The same with the room of another world, and what has to be copied for
    /// that.
    pub fn grown(&self, world: &GpuWorld) -> Result<(Self, Copies), Error> {
        let new = Self::new(world)?;
        let kept = [
            PIECE_LIST, SPOTS, SPEEDS, KEPT, NEXT, LINK_LIST, HEADS, PINS, PULLS, SOUGHT, ELEMENTS,
            FLOWS,
        ];
        let copies = kept
            .map(|number| (self.buffers[&number].clone(), new.buffers[&number].clone()))
            .into_iter()
            .chain([0, 1].map(|turn| (self.contacts[turn].clone(), new.contacts[turn].clone())));
        let copies = copies.collect();
        let clone = |entry: &Entry| Entry {
            generation: entry.generation,
            kind: entry.kind,
            points: entry.points.clone(),
            flows: entry.flows.clone(),
            elements: entry.elements.clone(),
            masses: entry.masses.clone(),
            slime: entry.slime,
        };
        let params = Params {
            cell_mask: new.params.cell_mask,
            block_mask: new.params.block_mask,
            contacts: new.params.contacts,
            ..self.params
        };
        let grown = Self {
            forgotten: self.forgotten.clone(),
            entries: self.entries.iter().map(clone).collect(),
            points: self.points.clone(),
            flows: self.flows.clone(),
            elements: self.elements.clone(),
            nodes: self.nodes.clone(),
            recolor: !self.nodes.is_empty(),
            pins: self.pins.clone(),
            damped: self.damped,
            params,
            cycles: self.cycles,
            // The neighbors are known, but not the sorted points.
            fresh: self.fresh | 1,
            ..new
        };
        Ok((grown, copies))
    }

    /// Let pins to a body hold another one, whose center of mass is elsewhere.
    pub fn move_pins(&mut self, queue: &wgpu::Queue, [from, to]: [u32; 2], shift: Vec3) {
        for at in 0..self.pins.len() {
            let Some(pin) = self.pins[at].filter(|pin| pin.body == Some(from)) else { continue };
            let anchor = pin.anchor + shift;
            self.pins[at] = Some(PinEntry { body: Some(to), anchor, ..pin });
            self.write_pin(queue, at);
        }
    }

    fn write_pin(&self, queue: &wgpu::Queue, at: usize) {
        let Some(pin) = self.pins[at] else { return };
        let node = self.entries[pin.piece as usize].points.start + pin.point;
        let found = GpuPin {
            point: node,
            body: pin.body.unwrap_or(NONE),
            anchor: pin.anchor.extend(0.0).to_array(),
            ..GpuPin::zeroed()
        };
        self.write(queue, PINS, at as u32, &[found]);
        self.write_head(queue, pin.piece, node, pin.body);
    }

    /// Room that is in use: points, slime, elements and pins.
    pub fn used(&self) -> [u32; 4] {
        [self.points.end, self.flows.end, self.elements.end, self.pins.len() as u32]
    }
}

/// Buffers to copy from and to.
pub(crate) type Copies = Vec<(wgpu::Buffer, wgpu::Buffer)>;

/// What tells how matter is doing.
pub(super) struct PointBuffers<'a> {
    pub spots: &'a wgpu::Buffer,
    pub speeds: &'a wgpu::Buffer,
    pub pieces: &'a wgpu::Buffer,
    pub felts: &'a wgpu::Buffer,
    /// The end of the points in use.
    pub points: u32,
    pub count: u32,
}

impl GpuElement {
    fn new((element, damping): &(Element, f32)) -> Self {
        let damping = *damping;
        match *element {
            Element::Spring { nodes: [a, b], length, compliance, .. } => Self {
                nodes: [a, b, NONE, NONE],
                give: [length, 0.0, 0.0],
                soft: compliance.min(1.0e20),
                damping,
                ..Self::default()
            },
            Element::Solid { nodes, rest, compliances, give, turn, .. } => Self {
                nodes,
                rest: [rest.x_axis, rest.y_axis, rest.z_axis]
                    .map(|column| column.extend(0.0).to_array()),
                give: give.to_array(),
                // Without poisson the volume is free, and WGSL may not know
                // infinity.
                soft: compliances[0].min(1.0e20),
                soft_volume: compliances[1].min(1.0e20),
                turn: turn.to_array(),
                damping,
                ..Self::default()
            },
        }
    }
}

/// The matter of a world while the commands of a step are written.
pub(crate) struct Work<'a> {
    matter: &'a GpuMatter,
    pipelines: &'a Pipelines,
    groups: &'a [wgpu::BindGroup],
    bodies: u32,
    linked: bool,
    pinned: bool,
}

type Pass<'a> = wgpu::ComputePass<'a>;

impl Work<'_> {
    fn set(&self, pass: &mut Pass<'_>, name: Name, number: u32) {
        let at = name as usize;
        pass.set_pipeline(&self.pipelines.with_matter().0[at].pipeline);
        pass.set_bind_group(0, &self.groups[at], &[]);
        self.pipelines.numbers.set(pass, number as usize);
    }

    fn each(&self, pass: &mut Pass<'_>, name: Name, number: u32, count: u32) {
        self.set(pass, name, number);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }

    fn each_point(&self, pass: &mut Pass<'_>, name: Name, number: u32) {
        self.each(pass, name, number, self.matter.params.points);
    }

    fn each_pin(&self, pass: &mut Pass<'_>, name: Name, number: u32) {
        if self.pinned {
            self.each(pass, name, number, self.matter.params.pins);
        }
    }

    fn each_flow(&self, pass: &mut Pass<'_>, name: Name, number: u32) {
        self.each(pass, name, number, self.matter.params.flows);
    }

    fn each_color(&self, pass: &mut Pass<'_>, name: Name, backwards: bool) {
        let Some(colors) = &self.matter.colors else { return };
        let sizes = &self.matter.color_sizes;
        self.set(pass, name, 0);
        for at in 0..sizes.len() {
            let at = if backwards { sizes.len() - 1 - at } else { at };
            pass.set_bind_group(1, colors, &[at as u32 * self.pipelines.numbers.stride]);
            pass.dispatch_workgroups(sizes[at].div_ceil(GROUP), 1, 1);
        }
    }

    /// Once the bodies are in their cells: what points may touch.
    pub fn start(&self, pass: &mut Pass<'_>) {
        self.each_point(pass, Name::start_points, 0);
        self.each(pass, Name::find_runners, 0, self.bodies);
        self.each_point(pass, Name::seek_shapes, 0);
        self.each_point(pass, Name::keep_touches, 0);
        self.each_pin(pass, Name::ready_pins, 0);
        if self.matter.params.carry != 1.0 {
            self.each_point(pass, Name::carry_links, 0);
            self.each(pass, Name::carry_elements, 0, self.matter.params.elements);
        }
    }

    /// Before bodies find out whether they have to stay awake.
    pub fn stir(&self, pass: &mut Pass<'_>) {
        self.each_point(pass, Name::stir_bodies, 0);
        self.each_pin(pass, Name::stir_pinned, 0);
    }

    /// Afterwards.
    pub fn settle(&self, pass: &mut Pass<'_>) {
        self.each_point(pass, Name::wake_touched, 0);
        self.each_pin(pass, Name::wake_pinned, 0);
        self.each(pass, Name::settle_pieces, 0, self.matter.params.pieces);
    }

    fn search(&self, pass: &mut Pass<'_>, substep: u32) {
        let p = self.pipelines;
        self.set(pass, Name::decide_search, substep);
        pass.dispatch_workgroups(1, 1, 1);
        let params = &self.matter.params;
        let cells = params.cell_mask + 1;
        let most = [
            params.points.div_ceil(64),
            cells.div_ceil(64),
            cells.div_ceil(256),
            cells.div_ceil(65_536),
            1,
        ];
        // Either the GPU starts no workgroups where there is nothing to seek,
        // or the first of its sizes tells them so.
        let direct = p.is_direct();
        let sizes = &self.matter.buffers[&SEARCH_SIZES];
        let dispatch = |pass: &mut Pass<'_>, size: usize| {
            if direct {
                pass.set_bind_group(1, &self.matter.search_number, &[0]);
                pass.dispatch_workgroups(most[size], 1, 1);
            } else {
                p.numbers.set(pass, 1);
                pass.dispatch_workgroups_indirect(sizes, 12 * size as u64);
            }
        };
        let some = |pass: &mut Pass<'_>, name: Name, size: usize| {
            self.set(pass, name, 1);
            dispatch(pass, size);
        };
        some(pass, Name::clear_cells, 1);
        some(pass, Name::count_points, 0);
        let [low, high] = &self.matter.sums;
        for (stage, sums, size) in
            [(0, low, 2), (0, high, 3), (1, high, 4), (2, high, 3), (2, low, 2)]
        {
            pass.set_pipeline(&p.scan[stage]);
            pass.set_bind_group(0, sums, &[]);
            dispatch(pass, size);
        }
        some(pass, Name::sort_points, 0);
        some(pass, Name::find_links, 0);
    }

    fn push_bodies(&self, pass: &mut Pass<'_>) {
        self.each(pass, Name::push_bodies, 0, self.bodies);
    }

    /// The first part of a substep, where all but the first have number 1.
    pub fn begin(&self, pass: &mut Pass<'_>, substep: u32) {
        self.each_point(pass, Name::begin_points, 0);
        if self.linked {
            self.search(pass, substep);
        } else if substep == 0 {
            self.each_point(pass, Name::note_points, 0);
        }
        self.each(pass, Name::ready_bodies, substep, self.bodies);
        self.each_point(pass, Name::look_at_bodies, 0);
        if self.linked {
            self.each_point(pass, Name::look_at_points, 0);
        }
        self.each_pin(pass, Name::count_pins, 0);
        self.each_point(pass, Name::warm_points, 0);
        self.each_pin(pass, Name::warm_pins, 0);
        self.push_bodies(pass);
        if !self.matter.color_sizes.is_empty() {
            self.each_color(pass, Name::warm_elements, false);
            self.pass_on(pass, 0);
        }
        let params = &self.matter.params;
        if params.flows > 0 {
            self.set(pass, Name::clear_nodes, 0);
            pass.dispatch_workgroups(params.block_mask + 1, 1, 1);
            self.each(pass, Name::clear_blocks, 0, params.block_mask + 1);
            self.each_flow(pass, Name::mark_blocks, 0);
            self.each_flow(pass, Name::measure_flows, 0);
            self.each(pass, Name::plan_flows, 0, params.pieces);
            for cycle in 0..self.matter.cycles {
                self.each_flow(pass, Name::fill_grid, cycle);
                self.each_flow(pass, Name::read_grid, cycle);
            }
        }
    }

    fn pass_on(&self, pass: &mut Pass<'_>, ahead: u32) {
        if self.pinned {
            self.each_pin(pass, Name::pass_on, ahead);
            self.push_bodies(pass);
        }
    }

    /// Solve all contacts and pins once.
    pub fn solve(&self, pass: &mut Pass<'_>, bias: bool) {
        let bias = u32::from(bias);
        let first = if self.linked { Name::solve_links } else { Name::copy_speeds };
        self.each_point(pass, first, bias);
        self.each_point(pass, Name::solve_touches, bias);
        self.each_pin(pass, Name::solve_pins, bias);
        self.each_point(pass, Name::take_speeds, 0);
        self.push_bodies(pass);
    }

    pub fn advance(&self, pass: &mut Pass<'_>) {
        self.each_point(pass, Name::advance_points, 0);
        if self.matter.params.flows > 0 {
            self.each_flow(pass, Name::advance_flows, 0);
        }
        if !self.matter.color_sizes.is_empty() {
            // Forth and back, or what the elements remember would swing up.
            self.each_color(pass, Name::solve_elements, false);
            self.each_color(pass, Name::solve_elements, true);
            self.each_point(pass, Name::follow_elements, 0);
            if self.matter.damped {
                self.each_color(pass, Name::damp_elements, false);
            }
            self.pass_on(pass, 1);
        }
    }

    pub fn finish(&self, pass: &mut Pass<'_>) {
        self.each_point(pass, Name::finish_points, 0);
        self.each(pass, Name::rest_pieces, 0, self.matter.params.pieces);
    }
}

/// The points of a piece of matter, read back from the GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct PointReading {
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub sleeping: bool,
}

/// Matter behaves like in a [`World`](crate::World). It needs room, see
/// [`Capacity::with_points`](super::Capacity::with_points).
impl GpuWorld {
    fn with_matter<T>(
        &mut self,
        work: impl FnOnce(&mut GpuMatter, &GpuWorld) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut matter = match self.matter.take() {
            Some(matter) => matter,
            None => Box::new(GpuMatter::new(self)?),
        };
        let result = work(&mut matter, self);
        self.matter = Some(matter);
        result
    }

    /// Make room for more points, slime, elements and pins.
    pub(crate) fn make_room_for_matter(&mut self, more: [u32; 4]) -> Result<(), Error> {
        let used = self.matter.as_ref().map_or([0; 4], |matter| matter.used());
        let old = *self.capacity();
        let room = [old.points, old.slime, old.elements, old.pins];
        let mut wanted = room;
        for at in 0..4 {
            let needed = used[at] + more[at];
            if needed > room[at] {
                wanted[at] = needed + needed / 4 + 64;
            }
        }
        let [points, slime, elements, pins] = wanted;
        // Before the first piece there is nothing to copy.
        self.grow(Capacity { points, slime, elements, pins, ..old })
    }

    pub fn add_grains(&mut self, grains: Grains, places: &[Vec3]) -> Result<MatterHandle, Error> {
        let masses = vec![grains.mass(); places.len()];
        self.with_matter(|matter, world| {
            matter.add(world, grains.kind(), places, masses, None, None)
        })
    }

    pub fn add_soft(&mut self, soft: &Soft) -> Result<MatterHandle, Error> {
        let masses = soft.masses()?;
        self.with_matter(|matter, world| {
            matter.add(world, soft.kind(), &soft.nodes, masses, None, Some(soft))
        })
    }

    pub fn add_slime(&mut self, slime: Slime, places: &[Vec3]) -> Result<MatterHandle, Error> {
        slime.validate()?;
        let masses = vec![slime.mass(); places.len()];
        self.with_matter(|matter, world| {
            matter.add(world, slime.kind(), places, masses, Some(slime), None)
        })
    }

    pub fn remove_matter(&mut self, matter: MatterHandle) -> Result<(), Error> {
        self.with_matter(|all, world| all.remove(&world.queue, matter))
    }

    /// Put all points of a piece elsewhere, and give them other velocities.
    pub fn set_points(
        &mut self,
        matter: MatterHandle,
        positions: &[Vec3],
        velocities: &[Vec3],
    ) -> Result<(), Error> {
        self.with_matter(|all, world| {
            let entry = all.piece(matter)?;
            let count = entry.points.len();
            if positions.len() != count
                || velocities.len() != count
                || !positions.iter().chain(velocities).all(|value| value.is_finite())
            {
                return Err(Error::InvalidInput("a finite place and velocity for each point"));
            }
            let spots: Vec<[f32; 4]> = positions
                .iter()
                .zip(&entry.masses)
                .map(|(place, mass)| place.extend(mass.recip()).to_array())
                .collect();
            let speeds: Vec<[f32; 4]> = velocities
                .iter()
                .map(|velocity| velocity.extend(matter.slot as f32).to_array())
                .collect();
            let first = entry.points.start;
            all.write(&world.queue, SPOTS, first, &spots);
            all.write(&world.queue, SPEEDS, first, &speeds);
            all.wake_piece(&world.queue, matter.slot);
            all.fresh |= 1;
            Ok(())
        })
    }

    /// Hold a point to a body, at an anchor seen from the body, or to a place
    /// in the world. The body feels the pull.
    pub fn pin_point(
        &mut self,
        matter: MatterHandle,
        point: usize,
        body: Option<GpuBody>,
        anchor: Vec3,
    ) -> Result<(), Error> {
        let body = body.map(|body| self.check(body)).transpose()?;
        if let Some(body) = body {
            self.wake(body);
        }
        let anchor = body.map_or(anchor, |body| anchor - self.center_on(body));
        self.with_matter(|all, world| {
            let entry = all.piece(matter)?;
            if point >= entry.points.len() || !anchor.is_finite() {
                return Err(Error::InvalidInput("no such point, or an invalid anchor"));
            }
            let point = point as u32;
            all.unpin(&world.queue, matter.slot, point);
            let free = all.pins.iter().position(Option::is_none);
            let at = free.unwrap_or(all.pins.len());
            if at >= world.capacity().pins as usize {
                return Err(Error::InvalidInput("the GPU world has no room for another pin"));
            }
            let pin = Some(PinEntry { piece: matter.slot, point, body, anchor });
            if at == all.pins.len() {
                all.pins.push(pin);
            } else {
                all.pins[at] = pin;
            }
            all.write_pin(&world.queue, at);
            all.wake_piece(&world.queue, matter.slot);
            Ok(())
        })
    }

    /// Let go of a point.
    pub fn unpin_point(&mut self, matter: MatterHandle, point: usize) -> Result<(), Error> {
        self.with_matter(|all, world| {
            all.piece(matter)?;
            all.unpin(&world.queue, matter.slot, point as u32);
            all.wake_piece(&world.queue, matter.slot);
            Ok(())
        })
    }

    /// The position of every point, and its inverse mass, to draw them without
    /// going through the CPU. None while there never was any matter.
    pub fn point_buffer(&self) -> Option<&wgpu::Buffer> {
        self.matter.as_ref().map(|matter| matter.spots())
    }

    /// Where the points of a piece are in that buffer.
    pub fn point_range(&self, matter: MatterHandle) -> Result<Range<u32>, Error> {
        let all = self.matter.as_ref().ok_or(Error::Stale)?;
        Ok(all.piece(matter)?.points.clone())
    }

    /// Wait for the GPU and read the points of a piece. Stalls a game; meant
    /// for tests and saving.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_points(&mut self, matter: MatterHandle) -> Result<PointReading, Error> {
        let range = self.point_range(matter)?;
        let Some(all) = &self.matter else { return Err(Error::Stale) };
        let [spots, speeds, pieces] =
            [SPOTS, SPEEDS, PIECE_LIST].map(|number| all.buffers[&number].clone());
        let (at, size) = (u64::from(range.start) * 16, range.len() as u64 * 16);
        let vectors = |bytes: Vec<u8>| -> Vec<Vec3> {
            let list: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&bytes);
            list.iter().map(|value| Vec3::from_slice(value)).collect()
        };
        let positions = vectors(self.read_from(&spots, at, size));
        let velocities = vectors(self.read_from(&speeds, at, size));
        let asleep = self.read_from(&pieces, u64::from(matter.slot) * PIECE + ASLEEP, 4);
        Ok(PointReading { positions, velocities, sleeping: asleep != [0; 4] })
    }

    /// Wait for the GPU and read the impulse of all matter on a body in the
    /// last step, in N·s, and its moment about the center of mass.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_matter_load(&mut self, body: GpuBody) -> Result<(Vec3, Vec3), Error> {
        let bodies = self.with_parts(self.check(body)?);
        let Some(all) = &self.matter else { return Ok(Default::default()) };
        let buffer = all.buffers[&FELTS].clone();
        let mut sum = (Vec3::ZERO, Vec3::ZERO);
        for body in bodies {
            let bytes = self.read_from(&buffer, u64::from(body) * FELT, FELT);
            let both: [[f32; 4]; 2] = bytemuck::pod_read_unaligned(&bytes[LOAD..LOAD + 32]);
            sum.0 += Vec3::from_slice(&both[0]);
            sum.1 += Vec3::from_slice(&both[1]);
        }
        Ok(sum)
    }
}

impl GpuMatter {
    fn unpin(&mut self, queue: &wgpu::Queue, piece: u32, point: u32) {
        for at in 0..self.pins.len() {
            if self.pins[at].is_some_and(|pin| (pin.piece, pin.point) == (piece, point)) {
                self.drop_pin(queue, at);
            }
        }
    }

    fn wake_piece(&self, queue: &wgpu::Queue, piece: u32) {
        let at = u64::from(piece) * PIECE + 64;
        queue.write_buffer(&self.buffers[&PIECE_LIST], at, bytemuck::cast_slice(&[0u32; 2]));
    }
}
