//! Slime: material points that push each other through a grid (MLS-MPM).
//!
//! Every lump has a grid of its own that follows it, in blocks. The points of a
//! block first add to a copy of the nodes around it, so that threads don't
//! meet, and the sum comes out the same for any number of them.

use super::soft::outer;
use crate::{
    Error, Filter, Vec3,
    threads::{Pool, Shared},
};
use parry3d::math::Mat3;
use std::{collections::HashMap, ops::Range};

/// A soft material that slowly forgets its shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slime {
    /// Between points at rest, in meters. The cells of the grid are twice as
    /// long.
    pub spacing: f32,
    pub density: f32,
    /// Resistance to changes of shape, in Pa.
    pub shear: f32,
    /// Resistance to changes of volume, in Pa.
    pub bulk: f32,
    /// How fast it forgets its shape, per second. Zero makes it a jelly.
    pub flow: f32,
    /// How long wobbling goes on, in seconds: larger values end it sooner.
    pub damping: f32,
    pub friction: f32,
    pub filter: Filter,
}

impl Default for Slime {
    fn default() -> Self {
        Self {
            spacing: 0.06,
            density: 1100.0,
            shear: 1500.0,
            bulk: 20_000.0,
            flow: 3.0,
            damping: 0.002,
            friction: 0.5,
            filter: Filter::default(),
        }
    }
}

impl Slime {
    pub(crate) fn wave_speed(&self) -> f32 {
        ((self.bulk + 4.0 / 3.0 * self.shear) / self.density).sqrt()
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        let positive = |value: f32| value.is_finite() && value > 0.0;
        let valid = [self.spacing, self.density, self.shear, self.bulk].into_iter().all(positive)
            && self.flow.is_finite()
            && self.flow >= 0.0
            && self.damping.is_finite()
            && self.damping >= 0.0;
        if !valid {
            return Err(Error::InvalidInput("invalid slime"));
        }
        // A wave may cross ten cells in 1/480 s, which takes 34 cycles.
        if self.wave_speed() > 4800.0 * 2.0 * self.spacing {
            return Err(Error::InvalidInput("slime is too stiff for its spacing"));
        }
        Ok(())
    }
}

/// Edge of a block in cells, and of the copy around it in nodes.
const EDGE: i32 = 4;
const WIDE: usize = 8;
const NODES: usize = WIDE * WIDE * WIDE;
const BLOCK_NODES: usize = 64;

/// The affine motion of a point, its strain and its volume over that at rest.
#[derive(Clone, Copy, Debug)]
struct Inner {
    affine: Mat3,
    strain: Mat3,
    volume: f32,
}

impl Inner {
    const REST: Self = Self { affine: Mat3::ZERO, strain: Mat3::IDENTITY, volume: 1.0 };
}

/// Momentum, or velocity, and mass.
type Node = [f32; 4];

struct Lump {
    slime: Slime,
    points: Range<usize>,
    inner: Vec<Inner>,
    /// Points by block.
    order: Vec<u32>,
    blocks: Vec<Block>,
    grid: HashMap<[i32; 3], u32>,
    /// Blocks of the grid, and the copies that reach into each.
    cells: Vec<Vec<(u32, [i32; 3])>>,
    copies: Vec<Node>,
    nodes: Vec<Node>,
    drift: f32,
}

struct Block {
    at: [i32; 3],
    points: Range<usize>,
    /// The blocks of the grid around it.
    around: [u32; 27],
}

/// All slime of a world.
#[derive(Default)]
pub(super) struct Grid {
    lumps: Vec<Lump>,
}

struct Stencil {
    base: [i32; 3],
    weights: [Vec3; 3],
    /// From the point to the first node, in cells.
    delta: Vec3,
}

fn stencil(place: Vec3, cell: f32) -> Stencil {
    let q = place / cell;
    let base = (q - 0.5).floor();
    let f = q - base;
    let half = Vec3::splat(0.5);
    let weights = [
        half * (Vec3::splat(1.5) - f) * (Vec3::splat(1.5) - f),
        Vec3::splat(0.75) - (f - Vec3::ONE) * (f - Vec3::ONE),
        half * (f - half) * (f - half),
    ];
    Stencil { base: base.to_array().map(|x| x as i32), weights, delta: -f }
}

impl Stencil {
    fn each(&self, block: [i32; 3], mut work: impl FnMut(usize, f32, Vec3)) {
        let [x, y, z]: [i32; 3] =
            std::array::from_fn(|axis| self.base[axis] - EDGE * block[axis] + 1);
        let edge = WIDE as i32;
        debug_assert!([x, y, z].iter().all(|at| (0..=edge - 3).contains(at)));
        for k in 0..3 {
            for j in 0..3 {
                for i in 0..3 {
                    let weight = self.weights[i].x * self.weights[j].y * self.weights[k].z;
                    let node = (x + i as i32) + edge * ((y + j as i32) + edge * (z + k as i32));
                    let delta = self.delta + Vec3::new(i as f32, j as f32, k as f32);
                    work(node as usize, weight, delta);
                }
            }
        }
    }
}

impl Lump {
    fn cell(&self) -> f32 {
        2.0 * self.slime.spacing
    }

    /// Sort the points into blocks.
    fn sort(&mut self, positions: &[Vec3]) {
        let cell = self.cell();
        let mut keys: Vec<([i32; 3], u32)> = self
            .points
            .clone()
            .map(|point| {
                let base = stencil(positions[point], cell).base;
                (base.map(|x| x.div_euclid(EDGE)), (point - self.points.start) as u32)
            })
            .collect();
        keys.sort_unstable();
        self.order.clear();
        self.order.extend(keys.iter().map(|&(_, point)| point));
        self.blocks.clear();
        self.grid.clear();
        self.cells.clear();
        let mut at = 0;
        while at < keys.len() {
            let key = keys[at].0;
            let count = keys[at..].iter().take_while(|entry| entry.0 == key).count();
            let mine = self.blocks.len() as u32;
            let around = std::array::from_fn(|side| {
                let side = side as i32;
                let [x, y, z] = [side % 3 - 1, side / 3 % 3 - 1, side / 9 - 1];
                let place = [key[0] + x, key[1] + y, key[2] + z];
                let next = self.cells.len() as u32;
                let cell = *self.grid.entry(place).or_insert(next);
                if cell == next {
                    self.cells.push(Vec::new());
                }
                // Where the block of the grid starts in the copy.
                self.cells[cell as usize].push((mine, [x, y, z].map(|x| EDGE * x + 1)));
                cell
            });
            self.blocks.push(Block { at: key, points: at..at + count, around });
            at += count;
        }
        self.copies.resize(self.blocks.len() * NODES, [0.0; 4]);
        self.nodes.resize(self.cells.len() * BLOCK_NODES, [0.0; 4]);
        self.drift = 0.0;
    }

    /// Add up what the copies hold, into the momentum of the grid.
    fn gather(&mut self, pool: &mut Pool, fresh: bool) {
        let nodes = Shared::new(&mut self.nodes);
        let (cells, copies) = (&self.cells, &self.copies);
        pool.run(cells.len(), 8, &|range| {
            for cell in range {
                for at in 0..BLOCK_NODES {
                    // SAFETY: every node belongs to one block.
                    let node = unsafe { nodes.at(cell * BLOCK_NODES + at) };
                    if fresh {
                        *node = [0.0; 4];
                    }
                    let place =
                        [at as i32 % EDGE, at as i32 / EDGE % EDGE, at as i32 / (EDGE * EDGE)];
                    for (block, start) in &cells[cell] {
                        let [x, y, z]: [i32; 3] = std::array::from_fn(|k| place[k] + start[k]);
                        let edge = WIDE as i32;
                        if ![x, y, z].iter().all(|at| (0..edge).contains(at)) {
                            continue;
                        }
                        let from =
                            &copies[*block as usize * NODES + (x + edge * (y + edge * z)) as usize];
                        (0..4).for_each(|k| node[k] += from[k]);
                    }
                }
            }
        });
    }

    /// Give each copy the velocities of the grid.
    fn scatter(&mut self, pool: &mut Pool) {
        let copies = Shared::new(&mut self.copies);
        let (blocks, nodes) = (&self.blocks, &self.nodes);
        pool.run(blocks.len(), 4, &|range| {
            for block in range {
                for at in 0..NODES {
                    let place = [at % WIDE, at / WIDE % WIDE, at / (WIDE * WIDE)];
                    // Nodes -1 to 6 lie in blocks -1 to 1.
                    let of = place.map(|x| x.div_ceil(4));
                    let inside = place.map(|x| (x + 3) % 4);
                    let cell = blocks[block].around[of[0] + 3 * (of[1] + 3 * of[2])] as usize;
                    let node =
                        nodes[cell * BLOCK_NODES + inside[0] + 4 * (inside[1] + 4 * inside[2])];
                    let share = if node[3] > 0.0 { node[3].recip() } else { 0.0 };
                    // SAFETY: every block has its copy.
                    unsafe {
                        *copies.at(block * NODES + at) =
                            [node[0] * share, node[1] * share, node[2] * share, node[3]];
                    }
                }
            }
        });
    }

    fn flow(
        &mut self,
        pool: &mut Pool,
        positions: &[Vec3],
        offs: &mut [Vec3],
        velocities: &mut [Vec3],
        mass: f32,
        step: f32,
    ) {
        let cell = self.cell();
        let fastest = velocities[self.points.clone()]
            .iter()
            .map(|v| v.abs().max_element())
            .fold(0.0, f32::max);
        // Points were sorted for places up to a cell away.
        if self.blocks.is_empty() || self.drift >= 0.98 * cell {
            self.sort(positions);
        }
        let slime = self.slime;
        // Strained matter is stiffer.
        let tightest = self
            .inner
            .iter()
            .map(|inner| {
                let long =
                    inner.strain.x_axis.x.max(inner.strain.y_axis.y).max(inner.strain.z_axis.z);
                let lame = (slime.bulk - 2.0 / 3.0 * slime.shear).max(0.0);
                (lame * (1.0 - inner.volume.ln()).max(1.0) + 2.0 * slime.shear * long.max(1.0))
                    / inner.volume.min(1.0).powi(2)
            })
            .fold(0.0, f32::max);
        let wave = (tightest / slime.density).sqrt();
        let cycles = (step * wave / (0.3 * cell)).ceil().clamp(1.0, 64.0);
        let part = step / cycles;
        let first = self.points.start;
        let volume = mass / slime.density;
        for cycle in 0..cycles as u32 {
            {
                // The momentum of the points, once, and their stress.
                let copies = Shared::new(&mut self.copies);
                let (blocks, order, inner) = (&self.blocks, &self.order, &self.inner);
                let velocities = &*velocities;
                pool.run(blocks.len(), 2, &|range| {
                    for at in range {
                        let block = &blocks[at];
                        let mut copy = [[0.0; 4]; NODES];
                        for &point in &order[block.points.clone()] {
                            let inner = &inner[point as usize];
                            let at = first + point as usize;
                            let force =
                                -part * 4.0 / (cell * cell) * volume * stress(&slime, inner, part);
                            let (affine, speed, weight) = if cycle == 0 {
                                (force + mass * inner.affine, mass * velocities[at], mass)
                            } else {
                                (force, Vec3::ZERO, 0.0)
                            };
                            stencil(positions[at], cell).each(block.at, |node, share, delta| {
                                let push = share * (speed + affine * (cell * delta));
                                let node = &mut copy[node];
                                node[0] += push.x;
                                node[1] += push.y;
                                node[2] += push.z;
                                node[3] += share * weight;
                            });
                        }
                        for (k, node) in copy.into_iter().enumerate() {
                            // SAFETY: every block has its copy.
                            unsafe { *copies.at(at * NODES + k) = node };
                        }
                    }
                });
            }
            self.gather(pool, cycle == 0);
            self.scatter(pool);
            let last = cycle + 1 == cycles as u32;
            let inner = Shared::new(&mut self.inner);
            let speeds = Shared::new(velocities);
            let offs = Shared::new(offs);
            let (blocks, order, copies) = (&self.blocks, &self.order, &self.copies);
            pool.run(blocks.len(), 2, &|range| {
                for at in range {
                    let block = &blocks[at];
                    let copy = &copies[at * NODES..(at + 1) * NODES];
                    for &point in &order[block.points.clone()] {
                        let at = first + point as usize;
                        let (mut speed, mut affine) = (Vec3::ZERO, Mat3::ZERO);
                        stencil(positions[at], cell).each(block.at, |node, share, delta| {
                            let [x, y, z, _] = copy[node];
                            let velocity = share * Vec3::new(x, y, z);
                            speed += velocity;
                            affine += outer(velocity, delta);
                        });
                        affine *= 4.0 / cell;
                        // SAFETY: every point is in one block.
                        let inner = unsafe { inner.at(point as usize) };
                        inner.affine = affine;
                        // SAFETY: every point is in one block.
                        let off = unsafe { offs.at(at) };
                        *off = if cycle == 0 { Vec3::ZERO } else { *off } + part * speed;
                        if last {
                            *off -= step * speed;
                        }
                        strain(&slime, inner, part);
                        if last {
                            unsafe { *speeds.at(at) = speed };
                        }
                    }
                }
            });
        }
        let faster = velocities[self.points.clone()]
            .iter()
            .map(|v| v.abs().max_element())
            .fold(fastest, f32::max);
        // Contacts may still make them faster, but hardly by more.
        self.drift += 1.5 * step * faster + 1.0e-3 * cell;
    }
}

fn stress(slime: &Slime, inner: &Inner, step: f32) -> Mat3 {
    let lame = slime.bulk - 2.0 / 3.0 * slime.shear;
    // More would swing up.
    let damping = slime.damping.min(2.0 * step);
    let rate = 0.5 * damping * (inner.affine + inner.affine.transpose());
    let growth = rate.x_axis.x + rate.y_axis.y + rate.z_axis.z;
    slime.shear * (inner.strain - Mat3::IDENTITY + 2.0 * rate)
        + lame * (inner.volume.ln() + growth) * Mat3::IDENTITY
}

fn strain(slime: &Slime, inner: &mut Inner, step: f32) {
    let growth = Mat3::IDENTITY + step * inner.affine;
    let volume = growth.determinant();
    if volume.is_nan() || volume <= 0.1 {
        // It was turned inside out. Start afresh.
        (inner.strain, inner.volume) = (Mat3::IDENTITY, 1.0);
        return;
    }
    inner.volume = (inner.volume * volume).clamp(0.2, 5.0);
    let relaxed = -(-step * slime.flow).exp_m1();
    let round = inner.volume.powf(2.0 / 3.0);
    inner.strain = (1.0 - relaxed) * (growth * inner.strain * growth.transpose())
        + relaxed * round * Mat3::IDENTITY;
}

impl Grid {
    pub fn is_empty(&self) -> bool {
        self.lumps.is_empty()
    }

    pub fn add(&mut self, slime: Slime, points: Range<usize>) {
        self.lumps.push(Lump {
            slime,
            inner: vec![Inner::REST; points.len()],
            points,
            order: Vec::new(),
            blocks: Vec::new(),
            grid: HashMap::new(),
            cells: Vec::new(),
            copies: Vec::new(),
            nodes: Vec::new(),
            drift: 0.0,
        });
    }

    pub fn remove(&mut self, points: Range<usize>) {
        self.lumps.retain(|lump| lump.points != points);
        for lump in &mut self.lumps {
            if lump.points.start >= points.end {
                lump.points = lump.points.start - points.len()..lump.points.end - points.len();
            }
        }
    }

    /// All slime forgets its shape.
    pub fn reset(&mut self) {
        for lump in &mut self.lumps {
            lump.inner.fill(Inner::REST);
            lump.blocks.clear();
        }
    }

    /// Points were moved by hand.
    pub fn stir(&mut self) {
        self.lumps.iter_mut().for_each(|lump| lump.blocks.clear());
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flow(
        &mut self,
        pool: &mut Pool,
        awake: &[bool],
        owners: &[u32],
        positions: &[Vec3],
        // How much farther points get than their final speed says. They have to
        // move as their strain does, or fine slime tears itself apart.
        offs: &mut [Vec3],
        velocities: &mut [Vec3],
        inverse_masses: &[f32],
        step: f32,
    ) {
        for lump in &mut self.lumps {
            let first = lump.points.start;
            if awake[owners[first] as usize] {
                let mass = inverse_masses[first].recip();
                lump.flow(pool, positions, offs, velocities, mass, step);
            }
        }
    }
}
