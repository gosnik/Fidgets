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
#[cfg(feature = "gpu")]
pub(crate) use soft::Element;
pub use soft::{Soft, SoftSpring};

#[cfg(feature = "gpu")]
use crate::gpu::{GpuBody, GpuWorld, News};
use crate::{
    BodyHandle, Error, Filter, Vec3, World,
    solver::{Motion, Resist, SimBody, StepSettings},
    threads::{Pool, Shared},
    world::Sleep,
};
#[cfg(feature = "gpu")]
use parry3d::bounding_volume::{Aabb, BoundingVolume};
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

impl MatterHandle {
    /// A number that can be stored elsewhere.
    pub fn to_bits(self) -> u64 {
        u64::from(self.generation) << 32 | u64::from(self.slot)
    }

    pub fn from_bits(bits: u64) -> Self {
        Self { slot: bits as u32, generation: (bits >> 32) as u32 }
    }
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
    #[cfg(feature = "gpu")]
    source: Source,
    #[cfg(feature = "gpu")]
    watched: bool,
    /// The points while the GPU computes them. The piece has none itself then.
    #[cfg(feature = "gpu")]
    away: Option<Box<Away>>,
}

/// What a piece was made from, to make it again elsewhere.
#[cfg(feature = "gpu")]
#[derive(Clone, Debug)]
enum Source {
    Grains(Grains),
    Soft(Box<Soft>),
    Slime(Slime),
}

/// A piece that lives on the GPU.
#[cfg(feature = "gpu")]
#[derive(Debug)]
struct Away {
    handle: MatterHandle,
    range: std::ops::Range<u32>,
    masses: Vec<f32>,
    /// From some steps ago.
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    asleep: bool,
    /// News of steps before this one are out of date.
    since: u64,
    watched: bool,
    /// Changes for the GPU.
    orders: Vec<Order>,
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug)]
enum Order {
    Pin(u32, Option<BodyHandle>, Vec3),
    Unpin(u32),
    /// Take the points as they are here.
    Place,
}

impl Piece {
    /// How many points it has, wherever they are.
    fn points(&self) -> usize {
        #[cfg(feature = "gpu")]
        if let Some(away) = &self.away {
            return away.positions.len();
        }
        self.count
    }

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
    /// Pieces that the GPU can forget.
    #[cfg(feature = "gpu")]
    gone: Vec<MatterHandle>,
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
        #[cfg(feature = "gpu")] source: Source,
    ) -> Result<MatterHandle, Error> {
        let masses: Vec<f32> = masses.collect();
        check(&kind, places, &masses)?;
        let (first, count) = (self.positions.len(), places.len());
        let gone = self.pieces.iter().position(|piece| piece.kind.is_none());
        let slot = gone.unwrap_or(self.pieces.len());
        let generation = gone.map_or(1, |slot| self.pieces[slot].generation);
        let piece = Piece {
            generation,
            kind: Some(kind),
            first,
            count,
            idle: 0.0,
            asleep: false,
            resting: Vec::new(),
            #[cfg(feature = "gpu")]
            source,
            #[cfg(feature = "gpu")]
            watched: true,
            #[cfg(feature = "gpu")]
            away: None,
        };
        if gone.is_some() {
            self.pieces[slot] = piece;
        } else {
            self.pieces.push(piece);
        }
        self.positions.extend(places);
        self.velocities.resize(first + count, Vec3::ZERO);
        self.inverse_masses.extend(masses.iter().map(|mass| mass.recip()));
        self.owners.resize(first + count, slot as u32);
        self.pair_starts.clear();
        self.touch_starts.clear();
        Ok(MatterHandle { slot: slot as u32, generation })
    }

    fn remove(&mut self, handle: MatterHandle) -> Result<(), Error> {
        let range = self.piece(handle)?.range();
        let slot = handle.slot as usize;
        #[cfg(feature = "gpu")]
        if let Some(away) = self.pieces[slot].away.take() {
            self.gone.push(away.handle);
        }
        self.take_points(range);
        let piece = &mut self.pieces[slot];
        (piece.kind, piece.count) = (None, 0);
        piece.generation = piece.generation.wrapping_add(1).max(1);
        self.pins.retain(|pin| pin.piece != handle.slot);
        // Without any matter no step seeks them again.
        self.holds.clear();
        Ok(())
    }

    fn take_points(&mut self, range: std::ops::Range<usize>) {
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
        self.elements.remove(range.clone());
        self.grid.remove(range);
        self.offs.clear();
        self.active.clear();
        self.loads.clear();
        self.pair_starts.clear();
        self.touch_starts.clear();
    }

    fn wake(&mut self, slot: u32) {
        let piece = &mut self.pieces[slot as usize];
        #[cfg(feature = "gpu")]
        if piece.away.is_some() {
            return;
        }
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

/// Whether matter can be made of these points.
pub(crate) fn check(kind: &Kind, places: &[Vec3], masses: &[f32]) -> Result<(), Error> {
    if places.is_empty() || !places.iter().all(|place| place.is_finite()) {
        return Err(Error::InvalidInput("matter needs points at finite places"));
    }
    let valid = |value: f32| value.is_finite() && value > 0.0;
    if !valid(kind.radius) || !(kind.friction.is_finite() && kind.friction >= 0.0) {
        return Err(Error::InvalidInput("invalid radius or friction of matter"));
    }
    if !masses.iter().all(|&mass| valid(mass) && valid(mass.recip())) {
        return Err(Error::InvalidInput("points need a positive mass"));
    }
    Ok(())
}

impl Grains {
    pub(crate) fn kind(&self) -> Kind {
        let Self { radius, friction, filter, .. } = *self;
        Kind { radius, friction, filter, selfish: true }
    }

    pub(crate) fn mass(&self) -> f32 {
        self.density * ball_volume(self.radius)
    }
}

impl Soft {
    pub(crate) fn kind(&self) -> Kind {
        let Self { radius, friction, filter, .. } = *self;
        Kind { radius, friction, filter, selfish: false }
    }
}

impl Slime {
    pub(crate) fn kind(&self) -> Kind {
        let Self { spacing, friction, filter, .. } = *self;
        Kind { radius: 0.5 * spacing, friction, filter, selfish: false }
    }

    pub(crate) fn mass(&self) -> f32 {
        self.density * self.spacing.powi(3)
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
        let masses = places.iter().map(|_| grains.mass());
        self.matter.add(
            grains.kind(),
            places,
            masses,
            #[cfg(feature = "gpu")]
            Source::Grains(grains),
        )
    }

    pub fn add_soft(&mut self, soft: &Soft) -> Result<MatterHandle, Error> {
        let masses = soft.masses()?;
        let first = self.matter.positions.len() as u32;
        let handle = self.matter.add(
            soft.kind(),
            &soft.nodes,
            masses.iter().copied(),
            #[cfg(feature = "gpu")]
            Source::Soft(Box::new(soft.clone())),
        )?;
        self.matter.elements.add(soft, &masses, first);
        Ok(handle)
    }

    /// Slime that fills space around the places. They should be `spacing`
    /// apart, as [`fill_box`] makes them.
    pub fn add_slime(&mut self, slime: Slime, places: &[Vec3]) -> Result<MatterHandle, Error> {
        slime.validate()?;
        let masses = places.iter().map(|_| slime.mass());
        let first = self.matter.positions.len();
        let handle = self.matter.add(
            slime.kind(),
            places,
            masses,
            #[cfg(feature = "gpu")]
            Source::Slime(slime),
        )?;
        self.matter.grid.add(slime, first..first + places.len());
        Ok(handle)
    }

    pub fn remove_matter(&mut self, matter: MatterHandle) -> Result<(), Error> {
        self.matter.piece(matter)?;
        #[cfg(feature = "gpu")]
        self.wake_around(matter);
        self.matter.remove(matter)
    }

    pub fn points(&self, matter: MatterHandle) -> Option<Points<'_>> {
        let piece = self.matter.piece(matter).ok()?;
        #[cfg(feature = "gpu")]
        if let Some(away) = &piece.away {
            return Some(Points {
                positions: &away.positions,
                velocities: &away.velocities,
                radius: piece.kind?.radius,
                sleeping: away.asleep,
            });
        }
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
        #[cfg(feature = "gpu")]
        if let Some(away) = &mut self.matter.pieces[matter.slot as usize].away {
            let places = away.positions.iter_mut().zip(&mut away.velocities);
            places.enumerate().for_each(|(at, (place, velocity))| change(at, place, velocity));
            away.orders.push(Order::Place);
            away.since = u64::MAX;
            return Ok(());
        }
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
        let count = self.matter.piece(matter)?.points();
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
        #[cfg(feature = "gpu")]
        if let Some(away) = &mut self.matter.pieces[matter.slot as usize].away {
            away.orders.push(Order::Pin(point as u32, body, anchor));
        }
        Ok(())
    }

    /// Let go of a point.
    pub fn unpin_point(&mut self, matter: MatterHandle, point: usize) -> Result<(), Error> {
        self.matter.piece(matter)?;
        self.matter.wake(matter.slot);
        #[cfg(feature = "gpu")]
        self.wake_around(matter);
        self.matter.pins.retain(|pin| (pin.piece, pin.point as usize) != (matter.slot, point));
        #[cfg(feature = "gpu")]
        if let Some(away) = &mut self.matter.pieces[matter.slot as usize].away {
            away.orders.push(Order::Unpin(point as u32));
        }
        Ok(())
    }

    /// The impulse of all matter on a body in the last step, in N·s, and its
    /// moment about the center of mass. With matter on the GPU it is some steps
    /// old, and unknown in worlds of more than 4,096 bodies.
    pub fn matter_load(&self, body: BodyHandle) -> Option<(Vec3, Vec3)> {
        self.body(body)?;
        #[cfg(feature = "gpu")]
        if self.matter.away_count() > 0 {
            return self.split.as_ref()?.load(body.slot);
        }
        Some(self.matter.loads.get(body.slot as usize).copied().unwrap_or_default())
    }
}

/// Matter on the GPU.
#[cfg(feature = "gpu")]
impl Matter {
    pub fn point_count(&self) -> usize {
        self.pieces.iter().map(Piece::points).sum()
    }

    pub fn away_count(&self) -> usize {
        self.pieces.iter().filter(|piece| piece.away.is_some()).count()
    }

    /// Whether anyone wants to know where the points are.
    pub fn is_watched(&self) -> bool {
        self.pieces.iter().any(|piece| piece.away.as_ref().is_some_and(|away| away.watched))
    }

    /// Hand new pieces to the GPU, and what changed about the others.
    pub fn send_away(
        &mut self,
        gpu: &mut GpuWorld,
        bodies: &dyn Fn(u32) -> Option<GpuBody>,
    ) -> Result<(), Error> {
        for handle in self.gone.drain(..) {
            gpu.remove_matter(handle)?;
        }
        // At once for all, as the GPU copies everything to make room.
        let mut more = [0, 0, 0, self.pins.len() as u32];
        let new = |piece: &&Piece| piece.kind.is_some() && piece.away.is_none();
        for piece in self.pieces.iter().filter(new) {
            more[0] += piece.count as u32;
            match &piece.source {
                Source::Grains(_) => {}
                Source::Soft(soft) => {
                    more[2] += (soft.tetrahedra.len() + soft.springs.len()) as u32
                }
                Source::Slime(_) => more[1] += piece.count as u32,
            }
        }
        // Pins may also come to pieces that are there already.
        if more[0] + more[3] > 0 {
            gpu.make_room_for_matter(more)?;
        }
        for at in 0..self.pieces.len() {
            let piece = &self.pieces[at];
            if piece.kind.is_none() {
                continue;
            }
            if piece.away.is_none() {
                self.send_piece(gpu, at)?;
            }
            let Some(away) = &mut self.pieces[at].away else { continue };
            for order in std::mem::take(&mut away.orders) {
                let next = gpu.steps() + 1;
                match order {
                    Order::Pin(point, body, anchor) => {
                        // The body may be gone since, and the pin with it.
                        let known = body.map(|body| bodies(body.slot));
                        if known != Some(None) {
                            gpu.pin_point(away.handle, point as usize, known.flatten(), anchor)?;
                        }
                    }
                    Order::Unpin(point) => gpu.unpin_point(away.handle, point as usize)?,
                    Order::Place => {
                        gpu.set_points(away.handle, &away.positions, &away.velocities)?;
                        away.since = next;
                    }
                }
            }
        }
        Ok(())
    }

    fn send_piece(&mut self, gpu: &mut GpuWorld, at: usize) -> Result<(), Error> {
        let piece = &self.pieces[at];
        let range = piece.range();
        let positions = self.positions[range.clone()].to_vec();
        let velocities = self.velocities[range.clone()].to_vec();
        let masses = self.inverse_masses[range.clone()].iter().map(|mass| mass.recip()).collect();
        let handle = match &piece.source {
            Source::Grains(grains) => gpu.add_grains(*grains, &positions)?,
            Source::Soft(soft) => gpu.add_soft(soft)?,
            Source::Slime(slime) => gpu.add_slime(*slime, &positions)?,
        };
        let mut orders = Vec::new();
        let moves = velocities.iter().any(|&velocity| velocity != Vec3::ZERO);
        let same = !matches!(&piece.source, Source::Soft(soft) if soft.nodes != positions);
        if moves || !same {
            orders.push(Order::Place);
        }
        for pin in self.pins.iter().filter(|pin| pin.piece as usize == at) {
            let body = pin.body.map(|(slot, generation)| BodyHandle { slot, generation });
            orders.push(Order::Pin(pin.point, body, pin.anchor));
        }
        let away = Away {
            handle,
            range: gpu.point_range(handle)?,
            masses,
            positions,
            velocities,
            asleep: false,
            since: gpu.steps() + 1,
            watched: piece.watched,
            orders,
        };
        self.wake(at as u32);
        self.take_points(range);
        let piece = &mut self.pieces[at];
        (piece.first, piece.count, piece.asleep) = (0, 0, true);
        piece.away = Some(Box::new(away));
        Ok(())
    }

    /// Where the points were some steps ago.
    pub fn take_news(&mut self, news: &News) {
        for piece in &mut self.pieces {
            let Some(away) = &mut piece.away else { continue };
            let range = away.range.start as usize..away.range.end as usize;
            let (Some(spots), Some(speeds)) =
                (news.spots.get(range.clone()), news.speeds.get(range))
            else {
                continue;
            };
            let asleep = news.sleeping.get(away.handle.slot as usize) == Some(&true);
            if away.since > news.step || (asleep && away.asleep) {
                continue;
            }
            away.asleep = asleep;
            away.positions.clear();
            away.positions.extend(spots.iter().map(|spot| Vec3::from_slice(spot)));
            away.velocities.clear();
            away.velocities.extend(speeds.iter().map(|speed| Vec3::from_slice(speed)));
        }
    }

    /// Compute all pieces here again, from where they were last known.
    pub fn bring_home(&mut self) {
        self.gone.clear();
        for at in 0..self.pieces.len() {
            let Some(away) = self.pieces[at].away.take() else { continue };
            let first = self.positions.len();
            let count = away.positions.len();
            self.positions.extend(&away.positions);
            self.velocities.extend(&away.velocities);
            self.inverse_masses.extend(away.masses.iter().map(|mass| mass.recip()));
            self.owners.resize(first + count, at as u32);
            let piece = &mut self.pieces[at];
            (piece.first, piece.count, piece.asleep, piece.idle) = (first, count, false, 0.0);
            match &piece.source {
                Source::Grains(_) => {}
                Source::Soft(soft) => self.elements.add(soft, &away.masses, first as u32),
                Source::Slime(slime) => self.grid.add(*slime, first..first + count),
            }
        }
        self.pair_starts.clear();
        self.touch_starts.clear();
    }
}

#[cfg(feature = "gpu")]
impl World {
    /// Wake the bodies that may lie on or hang from a piece on the GPU.
    fn wake_around(&mut self, matter: MatterHandle) {
        let piece = &self.matter.pieces[matter.slot as usize];
        let (Some(away), Some(kind)) = (&piece.away, &piece.kind) else { return };
        let low = away.positions.iter().copied().reduce(Vec3::min).unwrap_or_default();
        let high = away.positions.iter().copied().reduce(Vec3::max).unwrap_or_default();
        let near = Aabb::new(low, high).loosened(2.0 * kind.radius + 0.05);
        let pins = self.matter.pins.iter().filter(|pin| pin.piece == matter.slot);
        let mut bodies: Vec<u32> = pins.filter_map(|pin| Some(pin.body?.0)).collect();
        bodies.extend(self.tree.intersect_aabb(&near).map(|slot| self.colliders.at(slot).body));
        // Nobody knows where the unseen ones are.
        let unseen = |body: &crate::body::RigidBody| body.away == crate::body::Away::Unseen;
        bodies.extend(self.bodies.iter().filter(|(_, body)| unseen(body)).map(|(slot, _)| slot));
        bodies.sort_unstable();
        bodies.dedup();
        for body in bodies {
            self.tell(body, crate::world::Change::Wake);
        }
    }

    /// Whether to hear where the points of a piece are while it is on the GPU.
    /// Games that draw it from the buffer there save time without.
    pub fn watch_points(&mut self, matter: MatterHandle, watch: bool) -> Result<(), Error> {
        self.matter.piece(matter)?;
        if let Some(away) = &mut self.matter.pieces[matter.slot as usize].away {
            away.watched = watch;
        }
        self.matter.pieces[matter.slot as usize].watched = watch;
        Ok(())
    }

    /// The name of a piece in [`Self::gpu`], if it is there.
    pub fn gpu_matter(&self, matter: MatterHandle) -> Option<MatterHandle> {
        Some(self.matter.piece(matter).ok()?.away.as_ref()?.handle)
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
