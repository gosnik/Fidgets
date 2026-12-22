//! Sand, slime and soft bodies.
//!
//! All of them are made of points with a radius. Points touch bodies and each
//! other in the same way whatever they belong to, and within the same substeps
//! in which bodies touch each other. So a stack that stands on sand weighs on
//! it in full, and nothing is handed over later.
//!
//! Many points push the same body or point at once. Each of `n` contacts of a
//! thing works with an `n`th of its mass, so that all can be solved at the
//! same time without pushing too hard. Both sides of a contact find the same
//! impulse, which keeps the momentum.

mod slime;
mod soft;
mod touch;

pub use slime::Slime;
pub use soft::{Soft, SoftSpring};

use crate::{
    BodyHandle, Error, Filter, Vec3, World,
    solver::{Motion, Resist, SimBody, StepSettings},
    threads::{Pool, Shared},
    world::Sleep,
};
use slime::Grid;
use soft::Elements;
use touch::{BodyTouch, Near, Pair};

const GRAIN: usize = 256;

/// Names a heap of grains, a soft body or a lump of slime in a world.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MatterHandle {
    pub(crate) slot: u32,
    pub(crate) generation: u32,
}

/// Sand, gravel or balls that don't roll: each grain is a ball that friction
/// holds and that never turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grains {
    pub radius: f32,
    /// Of a grain itself, in kg/m³.
    pub density: f32,
    /// Heaps get steeper than balls that roll would allow: 0.3 gives slopes of
    /// about 32 degrees like dry sand, 0.6 about 60.
    pub friction: f32,
    pub filter: Filter,
}

impl Default for Grains {
    fn default() -> Self {
        Self { radius: 0.05, density: 1600.0, friction: 0.3, filter: Filter::default() }
    }
}

/// The points of one piece of matter.
#[derive(Clone, Copy, Debug)]
pub struct Points<'a> {
    pub positions: &'a [Vec3],
    pub velocities: &'a [Vec3],
    pub radius: f32,
    pub sleeping: bool,
}

/// What all points of a piece have in common.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kind {
    pub radius: f32,
    pub friction: f32,
    pub filter: Filter,
    /// Whether its points touch each other.
    pub selfish: bool,
}

struct Piece {
    generation: u32,
    /// None once it was removed.
    kind: Option<Kind>,
    first: usize,
    count: usize,
    idle: f32,
    asleep: bool,
    /// Bodies that fell asleep with it.
    resting: Vec<u32>,
}

impl Piece {
    fn range(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.count
    }
}

/// Holds a point to a body or to a place in the world.
#[derive(Clone, Copy, Debug)]
struct Pin {
    piece: u32,
    point: u32,
    /// Slot and generation.
    body: Option<(u32, u32)>,
    /// Seen from the body, or in the world.
    anchor: Vec3,
    push: Vec3,
}

/// A pin during a step.
#[derive(Clone, Copy, Debug)]
struct Hold {
    pin: usize,
    point: u32,
    sim: u32,
    /// From the center of mass at the start of the step.
    arm: Vec3,
    center: Vec3,
    /// From the center of mass to where the point is now.
    lever: Vec3,
    push: Vec3,
    change: Vec3,
}

/// The bodies while a step lasts.
pub(crate) struct Around<'a, 'b> {
    pub bodies: &'a [SimBody],
    pub motions: &'a Shared<'b, Motion>,
    pub resists: &'a Shared<'b, Resist>,
}

/// All matter in a world.
#[derive(Default)]
pub(crate) struct Matter {
    pieces: Vec<Piece>,
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    inverse_masses: Vec<f32>,
    /// The piece of every point.
    owners: Vec<u32>,
    pins: Vec<Pin>,
    elements: Elements,
    grid: Grid,

    // For the step.
    /// Places and velocities before it.
    saved: (Vec<Vec3>, Vec<Vec3>),
    kinds: Vec<Kind>,
    active: Vec<u32>,
    awake: Vec<bool>,
    near: Near,
    pair_starts: Vec<u32>,
    pairs: Vec<Pair>,
    touch_starts: Vec<u32>,
    touches: Vec<BodyTouch>,
    /// Contacts by body, and where each body's are.
    by_body: Vec<u32>,
    body_starts: Vec<u32>,
    holds: Vec<Hold>,
    /// What elements see: points that a body holds are as heavy as it is.
    weights: Vec<f32>,
    /// What elements gave each point, only while something is held.
    pushes: Vec<Vec3>,
    /// How much farther slime gets than its speed says, if there is any.
    offs: Vec<Vec3>,
    crowds: Vec<u32>,
    body_crowds: Vec<u32>,
    next: Vec<Vec3>,
    /// How far points may have moved since pairs were sought.
    drift: f32,
    /// Impulse on each body slot in the last step, and its moment about the
    /// center of mass.
    pub loads: Vec<(Vec3, Vec3)>,
    /// Bodies at rest that must wake along with their matter.
    pub woken: Vec<u32>,
    places: Vec<touch::Place>,
}

impl Matter {
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    fn piece(&self, handle: MatterHandle) -> Result<&Piece, Error> {
        self.pieces
            .get(handle.slot as usize)
            .filter(|piece| piece.generation == handle.generation && piece.kind.is_some())
            .ok_or(Error::Stale)
    }

    fn add(
        &mut self,
        kind: Kind,
        places: &[Vec3],
        masses: impl Iterator<Item = f32>,
        velocity: Vec3,
    ) -> Result<MatterHandle, Error> {
        if places.is_empty() || !places.iter().all(|place| place.is_finite()) {
            return Err(Error::InvalidInput("matter needs points at finite places"));
        }
        let valid = |value: f32| value.is_finite() && value > 0.0;
        if !valid(kind.radius) || !(kind.friction.is_finite() && kind.friction >= 0.0) {
            return Err(Error::InvalidInput("invalid radius or friction of matter"));
        }
        if !velocity.is_finite() {
            return Err(Error::InvalidInput("invalid velocity"));
        }
        let masses: Vec<f32> = masses.collect();
        if !masses.iter().all(|&mass| valid(mass) && valid(mass.recip())) {
            return Err(Error::InvalidInput("points need a positive mass"));
        }
        let (first, count) = (self.positions.len(), places.len());
        let gone = self.pieces.iter().position(|piece| piece.kind.is_none());
        let slot = gone.unwrap_or(self.pieces.len());
        let generation = gone.map_or(0, |slot| self.pieces[slot].generation);
        let piece = Piece {
            generation,
            kind: Some(kind),
            first,
            count,
            idle: 0.0,
            asleep: false,
            resting: Vec::new(),
        };
        if gone.is_some() {
            self.pieces[slot] = piece;
        } else {
            self.pieces.push(piece);
        }
        self.positions.extend(places);
        self.velocities.resize(first + count, velocity);
        self.inverse_masses.extend(masses.iter().map(|mass| mass.recip()));
        self.owners.resize(first + count, slot as u32);
        self.pair_starts.clear();
        self.touch_starts.clear();
        Ok(MatterHandle { slot: slot as u32, generation })
    }

    fn remove(&mut self, handle: MatterHandle) -> Result<(), Error> {
        let range = self.piece(handle)?.range();
        let slot = handle.slot as usize;
        self.positions.drain(range.clone());
        self.velocities.drain(range.clone());
        self.inverse_masses.drain(range.clone());
        self.owners.drain(range.clone());
        for at in 0..self.pieces.len() {
            let piece = &mut self.pieces[at];
            if piece.kind.is_some() && piece.first > range.start {
                piece.first -= range.len();
            }
            // What lay on it falls.
            self.wake(at as u32);
        }
        let piece = &mut self.pieces[slot];
        (piece.kind, piece.count) = (None, 0);
        piece.generation = piece.generation.wrapping_add(1);
        self.pins.retain(|pin| pin.piece != handle.slot);
        self.elements.remove(range.clone());
        self.grid.remove(range);
        self.offs.clear();
        self.active.clear();
        self.loads.clear();
        self.pair_starts.clear();
        self.touch_starts.clear();
        Ok(())
    }

    fn wake(&mut self, slot: u32) {
        let piece = &mut self.pieces[slot as usize];
        (piece.asleep, piece.idle) = (false, 0.0);
        self.woken.append(&mut piece.resting);
    }

    /// Forget pins to a body that is gone.
    pub fn forget(&mut self, body: u32) {
        self.pins.retain(|pin| pin.body.is_none_or(|(slot, _)| slot != body));
    }

    // The substeps.

    pub fn begin(&mut self, pool: &mut Pool, around: &Around<'_, '_>, gravity: Vec3, step: f32) {
        self.find_pairs_again(pool, step);
        self.fall(pool, gravity, step);
        self.look(pool, around, step);
        self.warm_start(pool, around);
        self.weigh_held(around);
        let weights = if self.holds.is_empty() { &self.inverse_masses } else { &self.weights };
        self.elements.warm_start(
            pool,
            &self.awake,
            &self.owners,
            &mut self.velocities,
            weights,
            &mut self.pushes,
            step,
        );
        self.pass_on(around, 0.0);
        // The grid must feel what holds the slime up, or it finds that the
        // slime expands there, and lets it sink into itself.
        if !self.grid.is_empty() {
            self.offs.resize(self.positions.len(), Vec3::ZERO);
        }
        self.grid.flow(
            pool,
            &self.awake,
            &self.owners,
            &self.positions,
            &mut self.offs,
            &mut self.velocities,
            &self.inverse_masses,
            step,
        );
    }

    fn fall(&mut self, pool: &mut Pool, gravity: Vec3, step: f32) {
        let velocities = Shared::new(&mut self.velocities);
        let active = &self.active;
        pool.run(active.len(), 4 * GRAIN, &|range| {
            for &point in &active[range] {
                // SAFETY: each point is listed once.
                unsafe { *velocities.at(point as usize) += step * gravity };
            }
        });
    }

    pub fn advance(&mut self, pool: &mut Pool, around: &Around<'_, '_>, step: f32) {
        {
            let positions = Shared::new(&mut self.positions);
            let offs = &self.offs;
            let (active, velocities) = (&self.active, &self.velocities);
            pool.run(active.len(), 4 * GRAIN, &|range| {
                for &point in &active[range] {
                    let point = point as usize;
                    // SAFETY: each point is listed once.
                    unsafe { *positions.at(point) += step * velocities[point] };
                    if let Some(&off) = offs.get(point) {
                        // SAFETY: as above.
                        unsafe { *positions.at(point) += off };
                    }
                }
            });
        }
        let weights = if self.holds.is_empty() { &self.inverse_masses } else { &self.weights };
        self.elements.project(
            pool,
            &self.awake,
            &self.owners,
            &mut self.positions,
            &mut self.velocities,
            weights,
            &mut self.pushes,
            step,
        );
        self.pass_on(around, step);
        self.note_drift(step);
    }

    /// Forget a step that failed.
    pub fn undo(&mut self) {
        (self.positions, self.velocities) = std::mem::take(&mut self.saved);
        self.pairs.iter_mut().for_each(|pair| pair.push = Vec3::ZERO);
        self.touches.iter_mut().for_each(|touch| touch.push = Vec3::ZERO);
        self.pins.iter_mut().for_each(|pin| pin.push = Vec3::ZERO);
        self.drift = f32::INFINITY;
        self.grid.reset();
        self.elements.reset();
    }

    /// After the step: how long pieces have been slow. False if it failed.
    pub fn finish(&mut self, sleep: Option<Sleep>, dt: f32) -> bool {
        for hold in &self.holds {
            self.pins[hold.pin].push = hold.push;
        }
        let valid = self.active.iter().all(|&point| {
            self.positions[point as usize].is_finite()
                && self.velocities[point as usize].is_finite()
        });
        for piece in self.pieces.iter_mut().filter(|piece| piece.kind.is_some() && !piece.asleep) {
            let Some(sleep) = sleep else { continue };
            // A few loose points may tremble where all others rest.
            let limit = sleep.speed * sleep.speed;
            let speeds = self.velocities[piece.range()].iter().map(|v| v.length_squared());
            let (sum, most) = speeds.fold((0.0, 0.0f32), |(sum, most), v| (sum + v, most.max(v)));
            let slow = sum <= limit * piece.count as f32 && most <= 25.0 * limit;
            piece.idle = if slow { piece.idle + dt } else { 0.0 };
        }
        valid
    }

    /// Pieces that are computed, and how long they have been slow.
    pub fn awake_pieces(&self) -> impl Iterator<Item = (u32, f32)> {
        let awake = |piece: &Piece| piece.kind.is_some() && !piece.asleep;
        (0..)
            .zip(&self.pieces)
            .filter(move |(_, piece)| awake(piece))
            .map(|(at, piece)| (at, piece.idle))
    }

    pub fn piece_count(&self) -> usize {
        self.pieces.len()
    }

    /// Pieces and the bodies, by their places in the solver, that touch.
    pub fn body_links(&self) -> Vec<(u32, u32)> {
        let mut links = Vec::new();
        for (at, piece) in self.pieces.iter().enumerate().filter(|(_, piece)| !piece.asleep) {
            if self.touch_starts.len() > piece.first + piece.count {
                let touches = self.touch_starts[piece.first] as usize
                    ..self.touch_starts[piece.first + piece.count] as usize;
                let on = self.touches[touches].iter().filter(|touch| touch.is_on());
                links.extend(on.map(|touch| (at as u32, touch.sim())));
            }
        }
        links.extend(self.holds.iter().map(|hold| (self.pins[hold.pin].piece, hold.sim)));
        links.retain(|&(_, sim)| sim != 0);
        links.sort_unstable();
        links.dedup();
        links
    }

    /// Pieces that touch each other.
    pub fn piece_links(&self) -> Vec<(u32, u32)> {
        let mut links = Vec::new();
        for &point in &self.active {
            let at = point as usize;
            let mine = self.owners[at];
            let pairs = self.pair_starts[at] as usize..self.pair_starts[at + 1] as usize;
            let on = self.pairs[pairs].iter().filter(|pair| pair.is_on());
            let others = on.map(|pair| self.owners[pair.other() as usize]);
            links.extend(others.filter(|&other| other > mine).map(|other| (mine, other)));
        }
        links.sort_unstable();
        links.dedup();
        links
    }

    /// Let a piece rest, along with these bodies.
    pub fn sleep(&mut self, piece: u32, bodies: Vec<u32>) {
        let piece = &mut self.pieces[piece as usize];
        (piece.asleep, piece.resting) = (true, bodies);
        self.velocities[piece.first..piece.first + piece.count].fill(Vec3::ZERO);
    }
}

/// Places for points that fill a box, `spacing` apart.
pub fn fill_box(low: Vec3, high: Vec3, spacing: f32) -> Vec<Vec3> {
    let size = high - low;
    if !(spacing > 0.0 && size.is_finite() && size.min_element() >= 0.0) {
        return Vec::new();
    }
    let counts = (size / spacing + 1.0e-3).floor().max(Vec3::ONE);
    let start = 0.5 * (low + high) - 0.5 * spacing * (counts - Vec3::ONE);
    let [x, y, z] = counts.to_array().map(|count| count as usize);
    let mut places = Vec::with_capacity(x * y * z);
    for j in 0..y {
        for k in 0..z {
            for i in 0..x {
                places.push(start + spacing * Vec3::new(i as f32, j as f32, k as f32));
            }
        }
    }
    places
}

impl World {
    pub fn add_grains(&mut self, grains: Grains, places: &[Vec3]) -> Result<MatterHandle, Error> {
        let kind = Kind {
            radius: grains.radius,
            friction: grains.friction,
            filter: grains.filter,
            selfish: true,
        };
        let mass = grains.density * ball_volume(grains.radius);
        self.matter.add(kind, places, places.iter().map(|_| mass), Vec3::ZERO)
    }

    pub fn add_soft(&mut self, soft: &Soft) -> Result<MatterHandle, Error> {
        let masses = soft.masses()?;
        let kind = Kind {
            radius: soft.radius,
            friction: soft.friction,
            filter: soft.filter,
            selfish: false,
        };
        let first = self.matter.positions.len() as u32;
        let handle = self.matter.add(kind, &soft.nodes, masses.iter().copied(), Vec3::ZERO)?;
        self.matter.elements.add(soft, &masses, first);
        Ok(handle)
    }

    /// Slime that fills space around the places. They should be `spacing`
    /// apart, as [`fill_box`] makes them.
    pub fn add_slime(&mut self, slime: Slime, places: &[Vec3]) -> Result<MatterHandle, Error> {
        slime.validate()?;
        let kind = Kind {
            radius: 0.5 * slime.spacing,
            friction: slime.friction,
            filter: slime.filter,
            selfish: false,
        };
        let mass = slime.density * slime.spacing.powi(3);
        let first = self.matter.positions.len();
        let handle = self.matter.add(kind, places, places.iter().map(|_| mass), Vec3::ZERO)?;
        self.matter.grid.add(slime, first..first + places.len());
        Ok(handle)
    }

    pub fn remove_matter(&mut self, matter: MatterHandle) -> Result<(), Error> {
        self.matter.remove(matter)
    }

    pub fn points(&self, matter: MatterHandle) -> Option<Points<'_>> {
        let piece = self.matter.piece(matter).ok()?;
        Some(Points {
            positions: &self.matter.positions[piece.range()],
            velocities: &self.matter.velocities[piece.range()],
            radius: piece.kind?.radius,
            sleeping: piece.asleep,
        })
    }

    /// Change points one by one: `change` gets the index, the position and the
    /// velocity of each. Values that aren't finite stop the next step.
    pub fn edit_points(
        &mut self,
        matter: MatterHandle,
        mut change: impl FnMut(usize, &mut Vec3, &mut Vec3),
    ) -> Result<(), Error> {
        let range = self.matter.piece(matter)?.range();
        self.matter.wake(matter.slot);
        let state = &mut self.matter;
        let places = state.positions[range.clone()].iter_mut();
        for (at, (place, velocity)) in places.zip(&mut state.velocities[range]).enumerate() {
            change(at, place, velocity);
        }
        // Their neighbors may be others now.
        state.drift = f32::INFINITY;
        state.grid.stir();
        Ok(())
    }

    /// Hold a point to a body, at an anchor seen from the body, or to a place
    /// in the world. The body feels the pull.
    pub fn pin_point(
        &mut self,
        matter: MatterHandle,
        point: usize,
        body: Option<BodyHandle>,
        anchor: Vec3,
    ) -> Result<(), Error> {
        let count = self.matter.piece(matter)?.count;
        if point >= count || !anchor.is_finite() {
            return Err(Error::InvalidInput("no such point, or an invalid anchor"));
        }
        if let Some(body) = body {
            self.wake(body)?;
        }
        self.matter.wake(matter.slot);
        self.unpin_point(matter, point)?;
        self.matter.pins.push(Pin {
            piece: matter.slot,
            point: point as u32,
            body: body.map(|body| (body.slot, body.generation)),
            anchor,
            push: Vec3::ZERO,
        });
        Ok(())
    }

    /// Let go of a point.
    pub fn unpin_point(&mut self, matter: MatterHandle, point: usize) -> Result<(), Error> {
        self.matter.piece(matter)?;
        self.matter.wake(matter.slot);
        self.matter.pins.retain(|pin| (pin.piece, pin.point as usize) != (matter.slot, point));
        Ok(())
    }

    /// The impulse of all matter on a body in the last step, in N·s, and its
    /// moment about the center of mass.
    pub fn matter_load(&self, body: BodyHandle) -> Option<(Vec3, Vec3)> {
        self.body(body)?;
        Some(self.matter.loads.get(body.slot as usize).copied().unwrap_or_default())
    }
}

fn ball_volume(radius: f32) -> f32 {
    4.0 / 3.0 * std::f32::consts::PI * radius.powi(3)
}

/// What contacts between two kinds do, or None if they ignore each other.
fn mixed_friction(a: &Kind, b: &Kind) -> f32 {
    (a.friction * b.friction).sqrt()
}

type Settings<'a> = &'a StepSettings;
