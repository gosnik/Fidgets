//! Bounding-volume tree with preorder nodes, ported from `collision/bvh.hpp`.

use super::math::Vec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Bounds {
    pub lower: Vec3,
    pub upper: Vec3,
}

impl Bounds {
    /// Bounds of a moving sphere, rounded outward.
    pub fn moving_sphere(start: Vec3, end: Vec3, radius: f32) -> Self {
        let radius = f64::from(radius);
        let down = |x: f32| ((f64::from(x) - radius) as f32).next_down();
        let up = |x: f32| ((f64::from(x) + radius) as f32).next_up();
        Self {
            lower: Vec3::from(start.min(end).to_array().map(down)),
            upper: Vec3::from(start.max(end).to_array().map(up)),
        }
    }

    pub fn merge(self, other: Self) -> Self {
        Self { lower: self.lower.min(other.lower), upper: self.upper.max(other.upper) }
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        self.lower.cmple(other.upper).all() && other.lower.cmple(self.upper).all()
    }
}

#[derive(Clone, Debug)]
struct Node {
    bounds: Bounds,
    /// First node after this subtree.
    escape: u32,
    item: Option<u32>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct BoundsTree {
    nodes: Vec<Node>,
    updates: u32,
}

impl BoundsTree {
    /// Follow moved bounds, with a new tree now and then.
    pub fn update(&mut self, bounds: &[Bounds]) {
        self.updates = self.updates.wrapping_add(1);
        if self.nodes.len() != (2 * bounds.len()).saturating_sub(1) || self.updates % 64 == 0 {
            self.build(bounds);
            return;
        }
        for index in (0..self.nodes.len()).rev() {
            self.nodes[index].bounds = match self.nodes[index].item {
                Some(item) => bounds[item as usize],
                None => {
                    let second = self.nodes[index + 1].escape as usize;
                    self.nodes[index + 1].bounds.merge(self.nodes[second].bounds)
                }
            };
        }
    }

    pub fn build(&mut self, bounds: &[Bounds]) {
        self.nodes.clear();
        let mut order: Vec<_> = (0..bounds.len() as u32).collect();
        if !order.is_empty() {
            self.split(bounds, &mut order);
        }
    }

    fn split(&mut self, bounds: &[Bounds], order: &mut [u32]) {
        let index = self.nodes.len();
        let merged = order
            .iter()
            .map(|&item| bounds[item as usize])
            .reduce(Bounds::merge)
            .expect("a tree node holds items");
        let item = (order.len() == 1).then(|| order[0]);
        self.nodes.push(Node { bounds: merged, escape: index as u32 + 1, item });
        if item.is_some() {
            return;
        }
        let size = merged.upper - merged.lower;
        let axis = (1..3).fold(0, |best, axis| if size[axis] > size[best] { axis } else { best });
        let center = |item: u32| {
            let bounds = &bounds[item as usize];
            f64::from(bounds.lower[axis]) + f64::from(bounds.upper[axis])
        };
        let middle = order.len() / 2;
        order.select_nth_unstable_by(middle, |&a, &b| {
            center(a).total_cmp(&center(b)).then(a.cmp(&b))
        });
        let (first, second) = order.split_at_mut(middle);
        self.split(bounds, first);
        self.split(bounds, second);
        self.nodes[index].escape = self.nodes.len() as u32;
    }

    /// Indices of overlapping items, in ascending order.
    pub fn query(&self, bounds: &Bounds, found: &mut Vec<u32>) {
        found.clear();
        let mut index = 0;
        while let Some(node) = self.nodes.get(index) {
            if node.bounds.overlaps(bounds) {
                found.extend(node.item);
                index += 1;
            } else {
                index = node.escape as usize;
            }
        }
        found.sort_unstable();
    }
}

/// Pairs of spheres that are close, in ascending order. The list stays in use
/// until something has moved by a part of its margin.
#[derive(Clone, Debug, Default)]
pub(crate) struct Neighbors {
    tree: BoundsTree,
    spheres: Vec<Sphere>,
    pub pairs: Vec<Neighbor>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sphere {
    pub center: Vec3,
    pub radius: f32,
    /// Two fixed spheres are never a pair.
    pub fixed: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Neighbor {
    pub items: [u32; 2],
    /// For the narrow phase to remember what kept the pair apart.
    pub axis: u8,
}

/// Margin around each sphere. Beyond the limit, rounding could use it up.
const MARGIN: f32 = 0.02;
const FARTHEST: f32 = 1024.0;

impl Neighbors {
    /// List at least all pairs whose [`Bounds::moving_sphere`] overlap.
    pub fn update(&mut self, spheres: &[Sphere]) {
        let within = |v: Vec3, limit: f32| v.abs().cmple(Vec3::splat(limit)).all();
        let near = |old: &Sphere, new: &Sphere| {
            (old.radius, old.fixed) == (new.radius, new.fixed)
                && within(new.center - old.center, 0.9 * MARGIN)
                && within(new.center, FARTHEST)
        };
        if self.spheres.len() == spheres.len()
            && self.spheres.iter().zip(spheres).all(|(old, new)| near(old, new))
        {
            return;
        }
        self.spheres.clear();
        self.spheres.extend_from_slice(spheres);
        let bounds: Vec<_> = spheres
            .iter()
            .map(|s| Bounds::moving_sphere(s.center, s.center, s.radius + MARGIN))
            .collect();
        self.tree.update(&bounds);
        self.pairs.clear();
        let mut found = Vec::new();
        for (index, sphere) in (0u32..).zip(spheres) {
            if sphere.fixed {
                continue;
            }
            self.tree.query(&bounds[index as usize], &mut found);
            let others = found
                .iter()
                .filter(|&&other| other > index || other < index && spheres[other as usize].fixed);
            self.pairs.extend(
                others.map(|&other| Neighbor {
                    items: [index.min(other), index.max(other)],
                    axis: 0,
                }),
            );
        }
        self.pairs.sort_unstable_by_key(|pair| pair.items);
    }
}
