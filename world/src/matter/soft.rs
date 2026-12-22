//! Elastic bodies made of tetrahedra and springs.
//!
//! Each element is a constraint with a compliance (XPBD), solved once in every
//! substep. A tetrahedron resists the strain that is left when its rotation is
//! taken out (corotated linear elasticity). Its nine strains and its volume
//! are solved together, so that stiff ones don't overshoot. Elements keep the
//! force of the last substep, so that a body at rest is as stiff as its
//! material however many elements carry it.

use crate::{
    Error, Filter, Quat, Vec3,
    threads::{Pool, Shared},
};
use parry3d::math::Mat3;
use std::ops::Range;

/// Pulls two nodes back to the distance they start at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftSpring {
    pub nodes: [u32; 2],
    /// In N/m.
    pub stiffness: f32,
}

/// Describes a soft body. It rests in the shape that it starts in.
#[derive(Clone, Debug, PartialEq)]
pub struct Soft {
    pub nodes: Vec<Vec3>,
    pub tetrahedra: Vec<[u32; 4]>,
    /// For cloth and ropes.
    pub springs: Vec<SoftSpring>,
    /// Triangles to draw. They don't touch anything, the nodes do.
    pub surface: Vec<[u32; 3]>,
    /// Of the tetrahedra, in kg/m³.
    pub density: f32,
    /// Added to every node, in kg.
    pub node_mass: f32,
    /// Resistance to stretching, in Pa. Small tetrahedra can't be as stiff as
    /// one likes, see [`Soft::stiffest`].
    pub young: f32,
    /// How much it gets thinner when stretched, below 0.5.
    pub poisson: f32,
    /// How long wobbling goes on, in seconds: larger values end it sooner.
    pub damping: f32,
    /// Of the nodes, which are the balls that touch other things.
    pub radius: f32,
    pub friction: f32,
    pub filter: Filter,
}

impl Default for Soft {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            tetrahedra: Vec::new(),
            springs: Vec::new(),
            surface: Vec::new(),
            density: 1000.0,
            node_mass: 0.0,
            young: 50_000.0,
            poisson: 0.4,
            damping: 0.002,
            radius: 0.05,
            friction: 0.6,
            filter: Filter::default(),
        }
    }
}

pub(super) fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

fn volume(corners: [Vec3; 4]) -> f32 {
    let [a, b, c, d] = corners;
    (b - a).cross(c - a).dot(d - a) / 6.0
}

impl Soft {
    /// A box of `size` around a place, from cubes. Its nodes lie inside, so
    /// that their balls end where the box does.
    pub fn block(center: Vec3, size: Vec3, cells: [u32; 3]) -> Result<Self, Error> {
        let wrong = Error::InvalidInput("a soft box needs a positive size and 1 to 64 cells");
        if !center.is_finite()
            || !(size.is_finite() && size.min_element() > 0.0)
            || !cells.iter().all(|count| (1..=64).contains(count))
        {
            return Err(wrong);
        }
        let counts = Vec3::from_array(cells.map(|count| count as f32));
        // Balls of neighbors touch: the spacing is twice the radius.
        let radius = 0.5 * (size / (counts + Vec3::ONE)).min_element();
        let inner = size - Vec3::splat(2.0 * radius);
        let [x, y, z] = cells.map(|count| count + 1);
        let node = |i: u32, j: u32, k: u32| i + x * (j + y * k);
        let mut soft = Self { radius, ..Self::default() };
        for k in 0..z {
            for j in 0..y {
                for i in 0..x {
                    let part = Vec3::new(i as f32, j as f32, k as f32) / counts;
                    soft.nodes.push(center + (part - 0.5) * inner);
                }
            }
        }
        for k in 0..z - 1 {
            for j in 0..y - 1 {
                for i in 0..x - 1 {
                    let at = |c: u32| node(i + (c & 1), j + (c >> 1 & 1), k + (c >> 2));
                    // Five tetrahedra, mirrored in every other cube so that
                    // the faces of neighbors match.
                    let split = if (i + j + k) % 2 == 0 {
                        [[0, 1, 2, 4], [3, 2, 1, 7], [5, 4, 7, 1], [6, 7, 4, 2], [1, 2, 4, 7]]
                    } else {
                        [[1, 3, 0, 5], [2, 0, 3, 6], [4, 5, 6, 0], [7, 6, 5, 3], [0, 3, 5, 6]]
                    };
                    for corners in split {
                        let mut corners = corners.map(at);
                        if volume(corners.map(|node| soft.nodes[node as usize])) < 0.0 {
                            corners.swap(2, 3);
                        }
                        soft.tetrahedra.push(corners);
                    }
                }
            }
        }
        soft.surface = outside(&soft.tetrahedra);
        Ok(soft)
    }

    /// A sheet of springs that lies flat around a place. `mass` is that of the
    /// whole sheet.
    pub fn sheet(
        center: Vec3,
        size: [f32; 2],
        cells: [u32; 2],
        stiffness: f32,
        mass: f32,
    ) -> Result<Self, Error> {
        let positive = |value: f32| value.is_finite() && value > 0.0;
        if !center.is_finite()
            || ![size[0], size[1], stiffness, mass].into_iter().all(positive)
            || !cells.iter().all(|count| (1..=256).contains(count))
        {
            return Err(Error::InvalidInput("a sheet needs a positive size, stiffness and mass"));
        }
        let [x, z] = cells.map(|count| count + 1);
        let gaps = [size[0] / cells[0] as f32, size[1] / cells[1] as f32];
        let mut soft = Self {
            radius: 0.5 * gaps[0].min(gaps[1]),
            node_mass: mass / (x * z) as f32,
            ..Self::default()
        };
        for k in 0..z {
            for i in 0..x {
                let part = Vec3::new(i as f32 / cells[0] as f32, 0.5, k as f32 / cells[1] as f32);
                soft.nodes.push(center + (part - 0.5) * Vec3::new(size[0], 0.0, size[1]));
                let at = i + x * k;
                let (right, below) = (i + 1 < x, k + 1 < z);
                let mut join = |a: u32, b: u32, share: f32| {
                    soft.springs.push(SoftSpring { nodes: [a, b], stiffness: share * stiffness });
                };
                if right {
                    join(at, at + 1, 1.0);
                }
                if below {
                    join(at, at + x, 1.0);
                }
                if right && below {
                    join(at, at + x + 1, 0.5);
                    join(at + 1, at + x, 0.5);
                    soft.surface.extend([[at, at + x, at + 1], [at + 1, at + x, at + x + 1]]);
                }
            }
        }
        Ok(soft)
    }

    /// The largest `young` that all tetrahedra reach, for substeps of this many
    /// seconds. With more, some of them stay softer than they should be. The
    /// limit grows with the square of their size and of the number of substeps.
    pub fn stiffest(&self, substep: f32) -> Result<f32, Error> {
        let masses = self.masses()?;
        let limits = self.tetrahedra.iter().map(|nodes| {
            let corners = nodes.map(|node| self.nodes[node as usize]);
            let rest = rest_of(&corners);
            let weights = nodes.map(|node| masses[node as usize].recip());
            let (give, _) = axes_of(&response(&weights, &slopes(&rest)));
            let limit = SOFTEST * give.max_element() * substep * substep;
            (1.0 + self.poisson) / (volume(corners) * limit)
        });
        Ok(limits.fold(f32::INFINITY, f32::min))
    }

    pub(crate) fn masses(&self) -> Result<Vec<f32>, Error> {
        let count = self.nodes.len();
        let inside = |nodes: &[u32]| nodes.iter().all(|&node| (node as usize) < count);
        let positive = |value: f32| value.is_finite() && value > 0.0;
        let valid = self.tetrahedra.iter().all(|nodes| inside(nodes))
            && self.surface.iter().all(|nodes| inside(nodes))
            && self.springs.iter().all(|spring| {
                inside(&spring.nodes)
                    && spring.nodes[0] != spring.nodes[1]
                    && positive(spring.stiffness)
            });
        if !valid || !self.nodes.iter().all(|node| node.is_finite()) {
            return Err(Error::InvalidInput("a soft body names a node that it lacks"));
        }
        if !(self.node_mass >= 0.0
            && self.damping >= 0.0
            && self.damping.is_finite()
            && (self.tetrahedra.is_empty()
                || positive(self.density)
                    && positive(self.young)
                    && (0.0..0.4995).contains(&self.poisson)))
        {
            return Err(Error::InvalidInput("invalid material of a soft body"));
        }
        let mut masses = vec![self.node_mass; count];
        for nodes in &self.tetrahedra {
            let volume = volume(nodes.map(|node| self.nodes[node as usize]));
            if !positive(volume) {
                return Err(Error::InvalidInput("a tetrahedron is flat or inside out"));
            }
            nodes.iter().for_each(|&node| masses[node as usize] += 0.25 * volume * self.density);
        }
        Ok(masses)
    }
}

/// The triangles that belong to one tetrahedron only, seen from outside in
/// counterclockwise order.
fn outside(tetrahedra: &[[u32; 4]]) -> Vec<[u32; 3]> {
    let mut faces: Vec<([u32; 3], [u32; 3])> = Vec::with_capacity(4 * tetrahedra.len());
    for &[a, b, c, d] in tetrahedra {
        for face in [[a, c, b], [a, b, d], [a, d, c], [b, c, d]] {
            let mut key = face;
            key.sort_unstable();
            faces.push((key, face));
        }
    }
    faces.sort_unstable();
    let mut alone = Vec::new();
    let mut at = 0;
    while at < faces.len() {
        let same = faces[at..].iter().take_while(|face| face.0 == faces[at].0).count();
        if same == 1 {
            alone.push(faces[at].1);
        }
        at += same;
    }
    alone
}

/// How soft an element must be against its own mass. Below about 0.25, what the
/// elements remember swings up in stiff bodies that move freely.
const SOFTEST: f32 = 0.4;

/// How many elements a thread takes at once.
const ELEMENTS: usize = 24;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Element {
    /// `push` is the last correction per inverse mass, and `stress` the same per
    /// slope, in the frame of the element.
    Spring { nodes: [u32; 2], length: f32, compliance: f32, push: f32, along: Vec3 },
    Solid {
        nodes: [u32; 4],
        rest: Mat3,
        compliances: [f32; 2],
        give: Vec3,
        turn: Quat,
        stress: Mat3,
    },
}

impl Element {
    /// The elements of a soft body whose nodes start at `first`, with the
    /// damping of each.
    pub(crate) fn all(soft: &Soft, masses: &[f32], first: u32) -> Vec<(Self, f32)> {
        let mut list = Vec::with_capacity(soft.springs.len() + soft.tetrahedra.len());
        let place = |node: u32| soft.nodes[node as usize];
        for spring in &soft.springs {
            let [a, b] = spring.nodes;
            let element = Element::Spring {
                nodes: [a + first, b + first],
                length: place(a).distance(place(b)),
                compliance: spring.stiffness.recip(),
                push: 0.0,
                along: Vec3::ZERO,
            };
            list.push((element, soft.damping));
        }
        let shear = soft.young / (2.0 * (1.0 + soft.poisson));
        let lame = soft.young * soft.poisson / ((1.0 + soft.poisson) * (1.0 - 2.0 * soft.poisson));
        for &nodes in &soft.tetrahedra {
            let corners = nodes.map(place);
            let volume = volume(corners);
            let rest = rest_of(&corners);
            // Along these axes, each strain answers to its own stress only.
            let weights = nodes.map(|node| masses[node as usize].recip());
            let (give, axes) = axes_of(&response(&weights, &slopes(&rest)));
            let element = Element::Solid {
                nodes: nodes.map(|node| node + first),
                rest: rest * axes,
                give,
                compliances: [(2.0 * shear * volume).recip(), (lame * volume).recip()],
                turn: Quat::from_mat3(&axes),
                stress: Mat3::ZERO,
            };
            list.push((element, soft.damping));
        }
        list
    }

    pub(crate) fn nodes(&self) -> &[u32] {
        match self {
            Self::Spring { nodes, .. } => nodes,
            Self::Solid { nodes, .. } => nodes,
        }
    }

    fn nodes_mut(&mut self) -> &mut [u32] {
        match self {
            Self::Spring { nodes, .. } => nodes,
            Self::Solid { nodes, .. } => nodes,
        }
    }
}

/// The elements of all soft bodies.
#[derive(Default)]
pub(super) struct Elements {
    /// With the damping of each.
    list: Vec<(Element, f32)>,
    /// Elements of a color share no node.
    colors: Vec<Range<usize>>,
    /// Nodes that belong to an element, and where they are without it.
    nodes: Vec<u32>,
    before: Vec<Vec3>,
    /// The last substep.
    last: f32,
}

impl Elements {
    pub fn add(&mut self, soft: &Soft, masses: &[f32], first: u32) {
        self.list.extend(Element::all(soft, masses, first));
        self.sort();
    }

    pub fn remove(&mut self, points: Range<usize>) {
        let gone = |node: u32| points.contains(&(node as usize));
        self.list.retain(|(element, _)| !gone(element.nodes()[0]));
        for (element, _) in &mut self.list {
            for node in element.nodes_mut() {
                if *node as usize >= points.end {
                    *node -= points.len() as u32;
                }
            }
        }
        self.sort();
    }

    /// Forget all forces.
    pub fn reset(&mut self) {
        self.last = 0.0;
    }

    fn sort(&mut self) {
        self.nodes = self.list.iter().flat_map(|(element, _)| element.nodes()).copied().collect();
        self.nodes.sort_unstable();
        self.nodes.dedup();
        let span = self.nodes.last().map_or(0, |&node| node as usize + 1);
        let mut used: Vec<u128> = vec![0; span];
        let mut colors: Vec<Vec<(Element, f32)>> = Vec::new();
        // Whatever finds no color in 128 is a group of its own.
        let mut late = Vec::new();
        for entry in self.list.drain(..) {
            let taken = entry.0.nodes().iter().fold(0, |bits, &node| bits | used[node as usize]);
            let color = taken.trailing_ones() as usize;
            if color >= 128 {
                late.push(vec![entry]);
                continue;
            }
            entry.0.nodes().iter().for_each(|&node| used[node as usize] |= 1 << color);
            if colors.len() <= color {
                colors.resize(color + 1, Vec::new());
            }
            colors[color].push(entry);
        }
        self.colors.clear();
        for group in colors.into_iter().chain(late) {
            self.colors.push(self.list.len()..self.list.len() + group.len());
            self.list.extend(group);
        }
    }

    /// Start with the forces of the last substep.
    pub fn warm_start(
        &mut self,
        pool: &mut Pool,
        awake: &[bool],
        owners: &[u32],
        velocities: &mut [Vec3],
        weights: &[f32],
        pushes: &mut [Vec3],
        step: f32,
    ) {
        let carry = if self.last > 0.0 { (step / self.last).powi(2) } else { 0.0 };
        self.last = step;
        let speeds = Shared::new(velocities);
        let pushes = (!pushes.is_empty()).then(|| Shared::new(pushes));
        let list = Shared::new(&mut self.list);
        for color in &self.colors {
            pool.run(color.len(), ELEMENTS, &|range| {
                for at in range {
                    // SAFETY: each element is met once.
                    let (element, _) = unsafe { list.at(color.start + at) };
                    if !awake[owners[element.nodes()[0] as usize] as usize] {
                        continue;
                    }
                    let give = |node: u32, push: Vec3| {
                        let node = node as usize;
                        // SAFETY: elements of a color share no node.
                        unsafe { *speeds.at(node) += weights[node] / step * push };
                        if let Some(pushes) = &pushes {
                            // SAFETY: as above.
                            unsafe { *pushes.at(node) += push / step };
                        }
                    };
                    match element {
                        Element::Spring { nodes: [a, b], push, along, .. } => {
                            *push *= carry;
                            give(*a, -*push * *along);
                            give(*b, *push * *along);
                        }
                        Element::Solid { nodes, rest, turn, stress, .. } => {
                            *stress *= carry;
                            let stress = Mat3::from_quat(*turn) * *stress;
                            for (&node, slope) in nodes.iter().zip(slopes(rest)) {
                                give(node, stress * slope);
                            }
                        }
                    }
                }
            });
        }
    }

    /// Run some work for all elements, those of a color side by side.
    fn each(
        &mut self,
        pool: &mut Pool,
        backwards: bool,
        awake: impl Fn(u32) -> bool + Sync,
        work: impl Fn(&mut Element, f32) + Sync,
    ) {
        let list = Shared::new(&mut self.list);
        for at in 0..self.colors.len() {
            let at = if backwards { self.colors.len() - 1 - at } else { at };
            let color = self.colors[at].clone();
            pool.run(color.len(), ELEMENTS, &|range| {
                for at in range {
                    // SAFETY: each element is met once.
                    let (element, damping) = unsafe { list.at(color.start + at) };
                    if awake(element.nodes()[0]) {
                        work(element, *damping);
                    }
                }
            });
        }
    }

    /// Move the nodes to where the elements want them, and correct their
    /// velocities.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        pool: &mut Pool,
        awake: &[bool],
        owners: &[u32],
        positions: &mut [Vec3],
        velocities: &mut [Vec3],
        weights: &[f32],
        pushes: &mut [Vec3],
        step: f32,
    ) {
        if self.list.is_empty() {
            return;
        }
        let awake = |node: u32| awake[owners[node as usize] as usize];
        self.before.clear();
        self.before.extend(self.nodes.iter().map(|&node| positions[node as usize]));
        let places = Shared::new(positions);
        let pushes = (!pushes.is_empty()).then(|| Shared::new(pushes));
        let felt = |node: u32, push: Vec3| {
            if let Some(pushes) = &pushes {
                // SAFETY: elements of a color share no node.
                unsafe { *pushes.at(node as usize) += push };
            }
        };
        // Forth and back, or what the elements remember would swing up.
        for backwards in [false, true] {
            self.each(pool, backwards, awake, |element, _| {
                // SAFETY of this and the next loop: elements of a color share
                // no node.
                let place = |node: u32| unsafe { places.at(node as usize) };
                let weight = |node: u32| weights[node as usize];
                match element {
                    Element::Spring { nodes, length, compliance, push, along } => {
                        let [a, b] = *nodes;
                        let apart = *place(b) - *place(a);
                        let long = apart.length();
                        if long > 1.0e-9 {
                            *along = apart / long;
                            let give = weight(a) + weight(b);
                            let soft = (*compliance / (step * step)).max(SOFTEST * give);
                            let more = -(long - *length + soft * *push) / (give + soft);
                            *push += more;
                            *place(a) -= weight(a) * more * *along;
                            *place(b) += weight(b) * more * *along;
                            felt(a, -more / step * *along);
                            felt(b, more / step * *along);
                        }
                    }
                    Element::Solid { nodes, rest, compliances, give, turn, stress } => {
                        let corners = nodes.map(|node| *place(node));
                        let weights = nodes.map(weight);
                        let stretch = gradient(&corners, &slopes(rest));
                        // In both rounds: stiff bodies diverge with an old turn.
                        follow(turn, &stretch);
                        let more = solid(&stretch, *give, *compliances, turn, stress, step);
                        for ((&node, slope), weight) in nodes.iter().zip(slopes(rest)).zip(weights)
                        {
                            *place(node) += weight * (more * slope);
                            felt(node, more * slope / step);
                        }
                    }
                }
            });
        }
        for (&node, &before) in self.nodes.iter().zip(&self.before) {
            let node = node as usize;
            velocities[node] += (positions[node] - before) / step;
        }
        if self.list.iter().all(|(_, damping)| *damping == 0.0) {
            return;
        }
        // Slow down changes of the strain, but no rotation.
        let speeds = Shared::new(velocities);
        self.each(pool, false, awake, |element, damping| {
            let speed = |node: u32| unsafe { speeds.at(node as usize) };
            let weight = |node: u32| weights[node as usize];
            if damping == 0.0 {
                return;
            }
            match element {
                Element::Spring { nodes: [a, b], compliance, along, .. } => {
                    let rate = (*speed(*b) - *speed(*a)).dot(*along);
                    let push = -rate / (weight(*a) + weight(*b) + *compliance / (step * damping));
                    *speed(*a) -= weight(*a) * push * *along;
                    *speed(*b) += weight(*b) * push * *along;
                    felt(*a, -push * *along);
                    felt(*b, push * *along);
                }
                Element::Solid { nodes, rest, compliances, give, turn, .. } => {
                    let r = Mat3::from_quat(*turn);
                    let slopes = slopes(rest);
                    let rate = r.transpose() * gradient(&nodes.map(|node| *speed(node)), &slopes);
                    let push = r * answer(&rate, *give, compliances[0] / (step * damping));
                    for (&node, slope) in nodes.iter().zip(slopes) {
                        *speed(node) += weight(node) * (push * slope);
                        felt(node, push * slope);
                    }
                }
            }
        });
    }
}

/// How the stretch changes with each corner.
fn slopes(rest: &Mat3) -> [Vec3; 4] {
    let back = rest.transpose();
    [-(back.x_axis + back.y_axis + back.z_axis), back.x_axis, back.y_axis, back.z_axis]
}

/// Follow the rotation in a stretch, starting from the last one. That it lags
/// a little behind only makes the element softer for a moment.
fn follow(turn: &mut Quat, stretch: &Mat3) {
    for _ in 0..4 {
        let r = Mat3::from_quat(*turn);
        let twist = r.x_axis.cross(stretch.x_axis)
            + r.y_axis.cross(stretch.y_axis)
            + r.z_axis.cross(stretch.z_axis);
        let size = r.x_axis.dot(stretch.x_axis)
            + r.y_axis.dot(stretch.y_axis)
            + r.z_axis.dot(stretch.z_axis);
        let change = twist / (size.abs() + 1.0e-9);
        let half = 0.5 * change;
        *turn = (Quat::from_xyzw(half.x, half.y, half.z, 1.0) * *turn).normalize();
        if change.length_squared() < 1.0e-10 {
            break;
        }
    }
}

/// How something at the corners changes along each axis.
fn gradient(values: &[Vec3; 4], slopes: &[Vec3; 4]) -> Mat3 {
    values.iter().zip(slopes).fold(Mat3::ZERO, |sum, (value, slope)| sum + outer(*value, *slope))
}

/// How the stretch gives way to a stress.
fn response(weights: &[f32; 4], slopes: &[Vec3; 4]) -> Mat3 {
    let parts = weights.iter().zip(slopes);
    parts.fold(Mat3::ZERO, |sum, (weight, slope)| sum + *weight * outer(*slope, *slope))
}

/// The symmetric stress that takes back a strain as far as its softness lets
/// it. `give` is how strains along the axes answer to a stress.
fn answer(strain: &Mat3, give: Vec3, soft: f32) -> Mat3 {
    let [a, b, c] = [strain.x_axis, strain.y_axis, strain.z_axis];
    let by = |value: f32, give: f32| -value / (give + soft);
    let xy = by(0.5 * (a.y + b.x), 0.5 * (give.x + give.y));
    let yz = by(0.5 * (b.z + c.y), 0.5 * (give.y + give.z));
    let zx = by(0.5 * (c.x + a.z), 0.5 * (give.z + give.x));
    Mat3::from_cols(
        Vec3::new(by(a.x, give.x), xy, zx),
        Vec3::new(xy, by(b.y, give.y), yz),
        Vec3::new(zx, yz, by(c.z, give.z)),
    )
}

/// The inverse of the edges at rest.
fn rest_of(corners: &[Vec3; 4]) -> Mat3 {
    let [a, b, c, d] = *corners;
    Mat3::from_cols(b - a, c - a, d - a).inverse()
}

/// The eigenvalues of a symmetric matrix and the rotation to its axes, by
/// Jacobi's method.
fn axes_of(matrix: &Mat3) -> (Vec3, Mat3) {
    let mut m = matrix.as_dmat3();
    let mut axes = glam::DMat3::IDENTITY;
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let off = m.col(q)[p];
            if off == 0.0 {
                continue;
            }
            let angle = 0.5 * (2.0 * off).atan2(m.col(q)[q] - m.col(p)[p]);
            let (sin, cos) = angle.sin_cos();
            let mut turn = glam::DMat3::IDENTITY;
            turn.col_mut(p)[p] = cos;
            turn.col_mut(q)[q] = cos;
            turn.col_mut(q)[p] = sin;
            turn.col_mut(p)[q] = -sin;
            m = turn.transpose() * m * turn;
            axes *= turn;
        }
    }
    (Vec3::new(m.x_axis.x as f32, m.y_axis.y as f32, m.z_axis.z as f32), axes.as_mat3())
}

/// Find the stress that a tetrahedron has at the end of the substep. Gives its
/// change, in the frame of the world.
fn solid(
    stretch: &Mat3,
    give: Vec3,
    compliances: [f32; 2],
    turn: &Quat,
    stress: &mut Mat3,
    step: f32,
) -> Mat3 {
    let r = Mat3::from_quat(*turn);
    let straight = r.transpose() * *stretch;
    let strain = 0.5 * (straight + straight.transpose()) - Mat3::IDENTITY;
    let limit = SOFTEST * give.max_element();
    let ease = (limit * step * step / compliances[0]).max(1.0);
    let [soft, soft_volume] = compliances.map(|compliance| ease * compliance / (step * step));
    // The strain without the stress so far.
    let strain = strain - *stress * Mat3::from_diagonal(give);
    let own = Vec3::new(strain.x_axis.x, strain.y_axis.y, strain.z_axis.z);
    let ease = (give + soft).recip();
    let volume = -soft * own.dot(ease) / (soft_volume + soft * give.dot(ease));
    let push = answer(&(strain + Mat3::from_diagonal(volume * give)), give, soft)
        + Mat3::from_diagonal(Vec3::splat(volume));
    let more = r * (push - *stress);
    *stress = push;
    more
}
