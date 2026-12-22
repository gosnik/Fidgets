//! Dry sand in a tray, ported from `SandToy` in `material_toys.cpp`.

use super::{
    elastic::due_steps,
    math::{bounded, Vec3},
};

const CELLS: i32 = 32;
const CELL: f32 = 0.18;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SandGrain {
    pub position: Vec3,
    pub velocity: Vec3,
    pub spin: Vec3,
    pub radius: f32,
    /// Index into the caller's palette.
    pub color: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SandTool {
    #[default]
    Rake,
    Dig,
    Pour,
}

/// Compliant grains with friction in a tray that tilts and can hold a sieve.
#[derive(Clone, Debug)]
pub struct SandTray {
    pub grains: Vec<SandGrain>,
    /// Tilt about X and Y.
    pub tilt: [f32; 2],
    pub sieve: bool,
    pub tool: SandTool,
    /// Color of poured grains.
    pub color: u32,
    /// Whether the tool is down.
    pub held: bool,
    pub target: Vec3,
    pub previous_target: Vec3,
    pending: f64,
}

impl Default for SandTray {
    fn default() -> Self {
        Self::new()
    }
}

fn radius(size: i32) -> f32 {
    0.057 + 0.009 * (size % 4) as f32
}

/// Grain forces and spin accelerations.
struct Loads {
    forces: Vec<Vec3>,
    spins: Vec<Vec3>,
}

impl Loads {
    /// Contact with another grain or something fixed. The normal points to `i`.
    fn contact(
        &mut self,
        grains: &[SandGrain],
        i: usize,
        j: Option<usize>,
        normal: Vec3,
        overlap: f32,
    ) {
        let a = &grains[i];
        let mut relative = a.velocity + a.spin.cross(-normal * a.radius);
        if let Some(b) = j.map(|j| &grains[j]) {
            relative -= b.velocity + b.spin.cross(normal * b.radius);
        }
        let closing = relative.dot(normal);
        let push = (overlap * 3500.0 - closing * 28.0).max(0.0);
        let slip = relative - normal * closing;
        let friction = bounded(slip * -18.0, push * 0.65);
        let force = normal * push + friction;
        self.forces[i] += force;
        self.spins[i] += (-normal * a.radius).cross(friction) / (0.4 * a.radius * a.radius);
        if let Some(j) = j {
            let b = &grains[j];
            self.forces[j] -= force;
            self.spins[j] += (normal * b.radius).cross(-friction) / (0.4 * b.radius * b.radius);
        }
    }
}

impl SandTray {
    pub const DT: f32 = 1.0 / 720.0;
    pub const CAPACITY: usize = 1400;

    pub fn new() -> Self {
        let mut grains = Vec::with_capacity(650);
        for index in 0..5 * 10 * 13 {
            let [x, y, z] = [index % 13, index / 13 % 10, index / 130];
            let jitter = 0.018 * ((x * 71 + y * 131 + z * 257) as f32).sin();
            grains.push(SandGrain {
                position: Vec3::new(
                    (x - 6) as f32 * 0.17 + jitter,
                    (y as f32 - 4.5) * 0.17 - jitter,
                    0.22 + z as f32 * 0.17 + jitter,
                ),
                velocity: Vec3::ZERO,
                spin: Vec3::ZERO,
                radius: radius(x * 17 + y * 7 + z * 3),
                color: z as u32,
            });
        }
        Self {
            grains,
            tilt: [0.0; 2],
            sieve: false,
            tool: SandTool::default(),
            color: 0,
            held: false,
            target: Vec3::ZERO,
            previous_target: Vec3::ZERO,
            pending: 0.0,
        }
    }

    /// Drop one grain above a point, unless the tray is full.
    pub fn pour(&mut self, point: Vec3) {
        if self.grains.len() >= Self::CAPACITY {
            return;
        }
        let index = self.grains.len() as i32;
        let mut position = point.clamp(Vec3::new(-1.8, -1.4, 1.0), Vec3::new(1.8, 1.4, 3.5));
        position.x += (index % 3 - 1) as f32 * 0.16;
        position.y += (index / 3 % 3 - 1) as f32 * 0.16;
        self.grains.push(SandGrain {
            position,
            velocity: Vec3::new(0.0, 0.0, -0.2),
            spin: Vec3::ZERO,
            radius: radius(index),
            color: self.color,
        });
    }

    pub fn step(&mut self) {
        const NONE: u32 = u32::MAX;
        let cell =
            |p: Vec3| [p.x + 2.8, p.y + 2.8, p.z].map(|x| ((x / CELL) as i32).clamp(0, CELLS - 1));
        let index = |[x, y, z]: [i32; 3]| ((z * CELLS + y) * CELLS + x) as usize;
        let grains = &mut self.grains;
        let mut heads = vec![NONE; (CELLS * CELLS * CELLS) as usize];
        let mut next = vec![NONE; grains.len()];
        for (i, grain) in grains.iter().enumerate() {
            let head = &mut heads[index(cell(grain.position))];
            next[i] = std::mem::replace(head, i as u32);
        }
        let pull = Vec3::new(self.tilt[1] * 4.0, -self.tilt[0] * 4.0, -4.0);
        let mut loads =
            Loads { forces: vec![pull; grains.len()], spins: vec![Vec3::ZERO; grains.len()] };
        for (i, a) in grains.iter().enumerate() {
            let [low, high] =
                [-1, 1].map(|step| cell(a.position).map(|c| (c + step).clamp(0, CELLS - 1)));
            for z in low[2]..=high[2] {
                for y in low[1]..=high[1] {
                    for x in low[0]..=high[0] {
                        let mut entry = heads[index([x, y, z])];
                        while entry != NONE {
                            let j = entry as usize;
                            entry = next[j];
                            if j <= i {
                                continue;
                            }
                            let delta = a.position - grains[j].position;
                            let distance = delta.length();
                            let reach = a.radius + grains[j].radius;
                            if distance < reach {
                                let normal =
                                    if distance > 1e-6 { delta / distance } else { Vec3::X };
                                loads.contact(grains, i, Some(j), normal, reach - distance);
                            }
                        }
                    }
                }
            }
            if a.position.z - a.radius < 0.12 {
                loads.contact(grains, i, None, Vec3::Z, 0.12 - a.position.z + a.radius);
            }
            for (axis, bound) in [2.0, 1.6].into_iter().enumerate() {
                let overlap = a.position[axis].abs() + a.radius - bound;
                if overlap > 0.0 {
                    let mut normal = Vec3::ZERO;
                    normal[axis] = if a.position[axis] > 0.0 { -1.0 } else { 1.0 };
                    loads.contact(grains, i, None, normal, overlap);
                }
            }
            if self.sieve {
                // Crossing round bars let only the smaller grains through.
                for axis in 0..2 {
                    let bar = (a.position[axis] / 0.2).round() * 0.2;
                    let mut delta = Vec3::ZERO;
                    delta[axis] = a.position[axis] - bar;
                    delta.z = a.position.z - 1.4;
                    let distance = delta.length();
                    let reach = a.radius + 0.025;
                    if distance < reach {
                        let normal = if distance > 1e-6 { delta / distance } else { Vec3::Z };
                        loads.contact(grains, i, None, normal, reach - distance);
                    }
                }
            }
            if self.held && self.tool != SandTool::Pour {
                let delta = a.position - self.target;
                let distance = delta.length();
                if distance < 0.4 {
                    let force = if self.tool == SandTool::Dig {
                        Vec3::new(delta.x, delta.y, 1.0) * 22.0
                    } else {
                        bounded(self.target - self.previous_target, 0.03) * 1300.0
                    };
                    loads.forces[i] += force * (1.0 - distance / 0.4);
                }
            }
        }
        for (grain, (force, spin)) in grains.iter_mut().zip(loads.forces.iter().zip(&loads.spins)) {
            grain.velocity = bounded(grain.velocity + *force * Self::DT, 8.0);
            grain.spin = bounded((grain.spin + *spin * Self::DT) * 0.999, 150.0);
            grain.position += grain.velocity * Self::DT;
        }
    }

    /// Run the fixed steps due after `elapsed` seconds.
    pub fn advance(&mut self, elapsed: f64) {
        if self.held && self.tool == SandTool::Pour && elapsed.is_finite() && elapsed > 0.0 {
            self.pour(Vec3::new(self.target.x, self.target.y, 2.8));
        }
        for _ in due_steps(&mut self.pending, elapsed, Self::DT) {
            self.step();
        }
    }
}
