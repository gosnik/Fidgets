//! Joints as they lie on the GPU.

use super::GpuBody;
use crate::{Joint, JointKind, Motor, Pose, Quat, Spring, Vec3};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;

const MOTOR: u32 = 1;
const HAS_GOAL: u32 = 2;
const RIGID: u32 = 4;
const LOW: u32 = 8;
const HIGH: u32 = 16;
const LOCK: u32 = 32;

const HOLD_POINT: u32 = 1;
const HOLD_TURN: u32 = 2;
const HOLD_AXIS: u32 = 4;

/// `Law` in types.wgsl.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
struct Law {
    low: f32,
    high: f32,
    goal: f32,
    speed: f32,
    stiffness: f32,
    damping: f32,
    strength: f32,
    does: u32,
}

/// WGSL may not know infinity.
fn finite(value: f32) -> f32 {
    value.clamp(-1.0e30, 1.0e30)
}

impl Law {
    const FIXED: Self = Self {
        low: 0.0,
        high: 0.0,
        goal: 0.0,
        speed: 0.0,
        stiffness: 0.0,
        damping: 0.0,
        strength: 0.0,
        does: LOCK,
    };

    fn new(limits: Option<[f32; 2]>, motor: Option<Motor>) -> Self {
        let mut law = Self::default();
        if let Some([low, high]) = limits {
            (law.low, law.high) = (finite(low), finite(high));
            law.does |= if low.is_finite() { LOW } else { 0 };
            law.does |= if high.is_finite() { HIGH } else { 0 };
        }
        if let Some(motor) = motor {
            law.does |= MOTOR;
            law.does |= if motor.target.is_some() { HAS_GOAL } else { 0 };
            law.does |= if motor.spring.damping == f32::INFINITY { RIGID } else { 0 };
            law.goal = motor.target.unwrap_or(0.0);
            law.speed = motor.speed;
            law.stiffness = motor.spring.stiffness;
            law.damping = finite(motor.spring.damping);
            law.strength = finite(motor.strength);
        }
        law
    }

    fn spring(spring: Spring, strength: f32) -> Self {
        Self::new(None, Some(Motor::target(0.0, spring, strength)))
    }
}

/// `Joint` in types.wgsl, up to what belongs to the GPU.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct JointShape {
    a: u32,
    b: u32,
    kind: u32,
    count: u32,
    arm_a: [f32; 3],
    holds: u32,
    arm_b: [f32; 3],
    ratio: f32,
    axes_a: [f32; 4],
    axes_b: [f32; 4],
    break_force: f32,
    break_torque: f32,
    springs: u32,
    unused: u32,
    laws: [Law; 6],
}

/// The rest of it.
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct JointLive {
    centers: [f32; 3],
    angle: f32,
    point: [f32; 3],
    pub force: f32,
    turn: [f32; 3],
    pub torque: f32,
    rows: [[f32; 4]; 6],
    pub broken: u32,
    pub position: f32,
    padding: [u32; 2],
    sums: [[f32; 4]; 2],
}

/// Bytes of a joint.
pub(crate) const JOINT: u64 = (size_of::<JointShape>() + size_of::<JointLive>()) as u64;

impl JointShape {
    /// `frames` are seen from the axes of each body's inertia.
    pub fn new(joint: &Joint<GpuBody>, frames: [Pose; 2]) -> Self {
        let everything = f32::INFINITY;
        let mut laws = Vec::with_capacity(6);
        let (mut holds, mut ratio, mut springs) = (0, 0.0, 0);
        let kind = match joint.kind {
            JointKind::Weld { linear, angular } => {
                for spring in [linear, angular].into_iter().flatten() {
                    laws.extend([Law::spring(spring, everything); 3]);
                }
                springs = u32::from(linear.is_some());
                holds |= if linear.is_none() { HOLD_POINT } else { 0 };
                holds |= if angular.is_none() { HOLD_TURN } else { 0 };
                0
            }
            JointKind::Ball { swing, twist, spring } => {
                laws.push(Law::new(twist, None));
                laws.push(Law::new(swing.map(|swing| [-everything, swing]), None));
                if let Some((spring, strength)) = spring {
                    laws.extend([Law::spring(spring, strength); 3]);
                }
                holds = HOLD_POINT;
                1
            }
            JointKind::Hinge { limits, motor } => {
                laws.push(Law::new(limits, motor));
                holds = HOLD_POINT | HOLD_AXIS;
                2
            }
            JointKind::Slider { limits, motor } => {
                laws.extend([Law::new(limits, motor), Law::FIXED, Law::FIXED]);
                holds = HOLD_TURN;
                3
            }
            JointKind::Distance { limits, spring } => {
                let motor =
                    spring.map(|(length, spring)| Motor::target(length, spring, everything));
                laws.push(Law::new(Some(limits), motor));
                4
            }
            JointKind::Mount { stiffness, damping } => {
                let spring = |axis: usize| Spring::new(stiffness[axis], damping[axis]);
                laws.extend((0..3).map(|axis| Law::spring(spring(axis), everything)));
                5
            }
            JointKind::Gear { ratio: wanted } => {
                laws.push(Law::FIXED);
                ratio = wanted;
                6
            }
        };
        let mut all = [Law::default(); 6];
        all[..laws.len()].copy_from_slice(&laws);
        Self {
            a: joint.bodies[0].index,
            b: joint.bodies[1].index,
            kind,
            count: laws.len() as u32,
            arm_a: frames[0].translation.to_array(),
            holds,
            arm_b: frames[1].translation.to_array(),
            ratio,
            axes_a: frames[0].rotation.normalize().to_array(),
            axes_b: frames[1].rotation.normalize().to_array(),
            break_force: finite(joint.break_force),
            break_torque: finite(joint.break_torque),
            springs,
            unused: 0,
            laws: all,
        }
    }
}

impl JointLive {
    /// Without impulses.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn warm(angle: f32, point: Vec3, turn: Vec3, rows: [[f32; 3]; 6]) -> Self {
        Self {
            angle,
            point: point.to_array(),
            turn: turn.to_array(),
            rows: rows.map(|[drive, low, high]| [drive, low, high, 0.0]),
            ..Self::default()
        }
    }

    /// For a place that holds no joint.
    pub fn none() -> Self {
        Self { broken: 1, ..Self::default() }
    }
}

/// The frame of a joint, seen from the axes of a body's inertia.
pub(crate) fn seen_from(frame: Pose, center: Vec3, own: Quat) -> Pose {
    let back = own.inverse();
    Pose::from_parts(back * (frame.translation - center), back * frame.rotation)
}

/// Give the joints colors, so that no two of a color share a movable body.
/// Returns the list for the GPU, and how many joints the largest colors have.
pub(crate) fn color(
    joints: impl Iterator<Item = (u32, [u32; 2])>,
    moves: impl Fn(u32) -> bool,
) -> (Vec<u32>, Vec<u32>) {
    let mut used: HashMap<u32, Vec<u64>> = HashMap::new();
    let mut colors: Vec<Vec<u32>> = Vec::new();
    for (joint, bodies) in joints {
        let taken = |word: usize| {
            let of = |body| used.get(body).and_then(|words| words.get(word)).copied();
            bodies.iter().filter_map(of).fold(0, |all, bits| all | bits)
        };
        let word = (0..).find(|&word| taken(word) != u64::MAX).unwrap_or(0);
        let color = 64 * word + taken(word).trailing_ones() as usize;
        for body in bodies.into_iter().filter(|&body| moves(body)) {
            let words = used.entry(body).or_default();
            words.resize(words.len().max(word + 1), 0);
            words[word] |= 1 << (color % 64);
        }
        colors.resize(colors.len().max(color + 1), Vec::new());
        colors[color].push(joint);
    }
    // The large ones first, as they get a dispatch each.
    colors.sort_by_key(|color| std::cmp::Reverse(color.len()));
    let mut list = vec![colors.len() as u32];
    let mut first = 1 + 2 * colors.len() as u32;
    for color in &colors {
        list.extend([first, color.len() as u32]);
        first += color.len() as u32;
    }
    colors.iter().for_each(|color| list.extend(color));
    (list, colors.iter().map(|color| color.len() as u32).collect())
}
