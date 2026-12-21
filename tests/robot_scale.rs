use std::sync::OnceLock;

use fidgets_physics::{
    Body, Collider, ColliderShape, Constraint, ContactSample, GpuContext, Impulse, PointJoint,
    RobotGpuContext, RobotScene, RobotWorld, Settings, Sleeping, WorldStatus,
};
use glam::{Quat, Vec3};

fn context() -> &'static RobotGpuContext {
    static CONTEXT: OnceLock<RobotGpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        let base = pollster::block_on(GpuContext::request())
            .unwrap_or_else(|error| panic!("a headless wgpu adapter is required: {error}"))
            .0;
        pollster::block_on(RobotGpuContext::new(&base))
            .unwrap_or_else(|error| panic!("robot GPU pipelines must compile: {error}"))
    })
}

fn settings(iterations: u32, gravity: f32) -> Settings {
    Settings { dt: 1.0 / 120.0, iterations, gravity: [0.0, 0.0, gravity] }
}

fn build(scene: RobotScene<'_>) -> RobotWorld {
    RobotWorld::from_scene(context(), &scene).unwrap()
}

fn cube(position: [f32; 3], half: f32) -> Body {
    Body { principal_inertia: [half * half * 2.0 / 3.0; 3], ..Body::sphere(position, half, 1.0) }
}

fn box_shape(body: Option<usize>, half: [f32; 3]) -> Collider {
    Collider::new(body, ColliderShape::Box { half_extents: half })
}

fn ball(body: usize, radius: f32) -> Collider {
    Collider::new(Some(body), ColliderShape::Capsule { radius, half_length: 0.0 })
}

/// A plane whose normal is +Z.
fn floor() -> Collider {
    Collider {
        orientation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2).to_array(),
        ..Collider::new(None, ColliderShape::HalfSpace)
    }
}

/// Small deterministic noise in 0..1.
struct Noise(u32);
impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }
}

/// A cloud of overlapping bodies of every shape, with masks and groups.
fn cloud(count: usize) -> (Vec<Body>, Vec<Collider>, Vec<i32>) {
    let mut noise = Noise(7);
    let mut bodies = Vec::new();
    let mut colliders = vec![floor(), box_shape(None, [3.0, 0.2, 3.0])];
    let mut groups = vec![0, 0];
    colliders[1].center = [0.0, 1.0, 0.5];
    for index in 0..count {
        let mut coordinate = |scale: f32| (noise.next() - 0.5) * scale;
        let position = [coordinate(4.0), coordinate(4.0), coordinate(4.0) + 1.5];
        let turn = Quat::from_scaled_axis(Vec3::new(coordinate(6.0), coordinate(6.0), coordinate(6.0)));
        let velocity = [coordinate(8.0), coordinate(8.0), coordinate(8.0)];
        let mut body = Body { orientation: turn.to_array(), linear_velocity: velocity, ..cube(position, 0.2) };
        if index % 11 == 0 {
            body.inverse_mass = 0.0;
        }
        bodies.push(body);
        let shape = match index % 4 {
            0 => ColliderShape::Box { half_extents: [0.25, 0.1, 0.3] },
            1 => ColliderShape::Capsule { radius: 0.12, half_length: 0.2 },
            2 => ColliderShape::Capsule { radius: 0.2, half_length: 0.0 },
            _ => ColliderShape::ConvexHull {
                points: [[-1.0, 0.0, -0.7], [1.0, 0.0, -0.7], [0.0, 1.0, -0.7], [0.0, 0.3, 0.9]]
                    .map(|p: [f32; 3]| p.map(|x| 0.25 * x))
                    .to_vec()
                    .into(),
            },
        };
        let mut collider = Collider::new(Some(index), shape);
        collider.center = [coordinate(0.2), 0.0, 0.0];
        collider.membership = if index % 5 == 0 { 2 } else { 1 };
        collider.collision_mask = if index % 7 == 0 { 1 } else { 3 };
        colliders.push(collider);
        groups.push([0, 0, 4, -3][index / 4 % 4]);
    }
    (bodies, colliders, groups)
}

type Key = ([usize; 2], u32);
fn keyed(contacts: &[ContactSample]) -> Vec<(Key, f32, [f32; 3])> {
    contacts
        .iter()
        .map(|c| ((c.colliders, c.manifold_point), c.generation_separation, c.normal_a_to_b))
        .collect()
}

/// The small path tests every eligible pair, so it checks the tree search.
#[test]
fn the_device_broad_phase_finds_every_contact_of_the_exhaustive_one() {
    let (bodies, colliders, groups) = cloud(170);
    let disabled = [[3, 9], [10, 100], [7, 8]];
    let scene = RobotScene {
        settings: settings(1, -10.0),
        bodies: &bodies,
        colliders: &colliders,
        collision_groups: &groups,
        disabled_body_pairs: &disabled,
        ..Default::default()
    };
    let mut small = build(scene);
    assert_eq!(small.pair_usage().unwrap(), None);
    let mut many = bodies.clone();
    many.extend((0..300).map(|i| Body::sphere([50.0 + i as f32, 0.0, 9.0], 0.1, 1.0)));
    let mut large = build(RobotScene { bodies: &many, ..scene });
    let a = small.advance_and_snapshot(1).unwrap();
    let b = large.advance_and_snapshot(1).unwrap();
    let usage = large.pair_usage().unwrap().unwrap();
    assert!(usage.active > 300 && usage.active < 8000, "{usage:?}");
    assert_eq!(usage.active, usage.peak);
    // One solver iteration can report a slightly different set of touching
    // points, so compare the points that were generated in overlap.
    let overlap = |contacts: &[ContactSample]| {
        keyed(contacts).into_iter().filter(|c| c.1 < 0.0).collect::<Vec<_>>()
    };
    let (a, b) = (overlap(&a.contacts), overlap(&b.contacts));
    assert!(a.len() > 150, "{}", a.len());
    assert_eq!(a, b);
}

/// A flat pyramid with gaps between neighbors.
fn pyramid(side: usize, layers: usize) -> (Vec<Body>, Vec<Collider>) {
    let mut bodies = Vec::new();
    let mut colliders = vec![floor()];
    for z in 0..layers {
        // Each layer is one box narrower, so that every box rests on four.
        let width = side - z;
        for index in 0..width * width {
            let [x, y] = [index % width, index / width].map(|i| 0.5 * i as f32 + 0.25 * z as f32);
            colliders.push(box_shape(Some(bodies.len()), [0.2; 3]));
            bodies.push(cube([x, y, 0.21 + 0.42 * z as f32], 0.2));
        }
    }
    (bodies, colliders)
}

#[test]
fn a_thousand_boxes_settle_and_the_floor_carries_their_weight() {
    let (bodies, colliders) = pyramid(20, 3);
    let mut world = build(RobotScene {
        settings: settings(12, -10.0),
        bodies: &bodies,
        colliders: &colliders,
        damping: 0.5,
        ..Default::default()
    });
    world.advance(180).unwrap();
    let report = world.advance_and_snapshot_averaged_contacts(30).unwrap();
    assert_eq!(report.state.status, WorldStatus::Ready);
    assert_eq!(report.state.completed_steps, 210);
    assert!((3..=9).contains(&report.schedule.colors), "{:?}", report.schedule);
    let weight = 10.0 * bodies.len() as f32;
    let carried: f32 =
        report.contacts.iter().filter(|c| c.bodies.contains(&None)).map(|c| c.normal_force).sum();
    assert!((carried / weight - 1.0).abs() < 0.02, "{carried} of {weight}");
    for (body, start) in report.state.bodies.iter().zip(&bodies) {
        let sunk = start.position[2] - body.position[2];
        assert!((-0.01..0.1).contains(&sunk), "{body:?} from {start:?}");
        assert!(Vec3::from(body.linear_velocity).length() < 0.2, "{body:?}");
    }
}

#[test]
fn free_collisions_conserve_momentum_and_repeat_exactly() {
    let mut noise = Noise(3);
    let mut bodies = Vec::new();
    let mut colliders = Vec::new();
    for index in 0..600 {
        // A jittered lattice, so that no pair overlaps at the start.
        let mut coordinate = |cell: usize| 0.55 * (cell as f32 - 4.0) + (noise.next() - 0.5) * 0.2;
        let position = Vec3::new(coordinate(index % 9), coordinate(index / 9 % 9), coordinate(index / 81));
        colliders.push(ball(index, 0.15));
        bodies.push(Body { linear_velocity: (-0.5 * position).to_array(), ..Body::sphere(position.to_array(), 0.15, 1.0 + (index % 3) as f32) });
    }
    let mut world = build(RobotScene { settings: settings(8, 0.0), bodies: &bodies, colliders: &colliders, ..Default::default() });
    let momentum = |bodies: &[Body]| {
        bodies.iter().map(|b| Vec3::from(b.linear_velocity) / b.inverse_mass).sum::<Vec3>()
    };
    let before = momentum(&bodies);
    let first = world.advance_and_snapshot(90).unwrap();
    assert_eq!(first.state.status, WorldStatus::Ready);
    assert!(first.contacts.len() > 50, "{}", first.contacts.len());
    let scale: f32 = bodies.iter().map(|b| Vec3::from(b.linear_velocity).length() / b.inverse_mass).sum();
    let drift = (momentum(&first.state.bodies) - before).length() / scale;
    assert!(drift < 2.0e-3, "{drift}");
    world.reset(&bodies).unwrap();
    let second = world.advance_and_snapshot(90).unwrap();
    assert_eq!(first.state.bodies, second.state.bodies);
    assert_eq!(first.contacts, second.contacts);
}

#[test]
fn long_hanging_chains_carry_the_weight_below_every_joint() {
    // Forty chains of ten links exceed the joint limit of the small path.
    let [chains, links] = [40, 10];
    let mut bodies = Vec::new();
    let mut constraints = Vec::new();
    for chain in 0..chains {
        for link in 0..links {
            let index = bodies.len();
            bodies.push(cube([chain as f32, 0.0, -0.1 - 0.2 * link as f32], 0.05));
            let above = (link > 0).then(|| index - 1);
            let anchor = if link > 0 { [0.0, 0.0, -0.1] } else { [chain as f32, 0.0, 0.0] };
            constraints.push(Constraint::Point(PointJoint::ball([above, Some(index)], [anchor, [0.0, 0.0, 0.1]])));
        }
    }
    let mut world = build(RobotScene { settings: settings(30, -10.0), bodies: &bodies, constraints: &constraints, ..Default::default() });
    world.advance(240).unwrap();
    let states = world.constraint_states().unwrap();
    assert_eq!(states.len(), 400);
    for (index, state) in states.iter().enumerate() {
        let below = 10.0 * (links - index % links) as f32;
        let force = Vec3::from(state.linear_multiplier).length();
        assert!((force - below).abs() < 0.02 * below + 0.1, "joint {index}: {force} for {below}");
    }
    let end = world.snapshot().unwrap().state;
    assert_eq!(end.status, WorldStatus::Ready);
    for (body, start) in end.bodies.iter().zip(&bodies) {
        assert!(Vec3::from(body.position).distance(start.position.into()) < 5.0e-3, "{body:?}");
    }
}

#[test]
fn large_worlds_support_retries_impulses_and_sleeping() {
    let (mut bodies, mut colliders) = pyramid(18, 1);
    let spinner = bodies.len();
    bodies.push(Body { angular_velocity: [0.0, 0.0, 80.0], ..cube([-5.0, 0.0, 5.0], 0.2) });
    colliders.push(box_shape(Some(spinner), [0.2; 3]));
    let scene = RobotScene { settings: settings(8, -10.0), bodies: &bodies, colliders: &colliders, ..Default::default() };
    let mut halved = build(RobotScene { max_step_halvings: 2, ..scene });
    let mut fine = build(RobotScene { settings: Settings { dt: 0.5 / 120.0, ..scene.settings }, ..scene });
    let push = Impulse { linear: [1.0, 0.0, 0.0], ..Default::default() };
    halved.schedule_impulse(10, 5, push).unwrap();
    fine.schedule_impulse(20, 5, push).unwrap();
    let a = halved.advance_and_snapshot(40).unwrap();
    let b = fine.advance_and_snapshot(80).unwrap();
    assert_eq!((a.state.completed_steps, b.state.completed_steps), (40, 80));
    assert_eq!(halved.step_report().unwrap().restarts, 40);
    assert!(a.state.bodies[5].position[0] - bodies[5].position[0] > 0.05);
    for (a, b) in a.state.bodies.iter().zip(&b.state.bodies) {
        assert!(Vec3::from(a.position).distance(b.position.into()) < 1.0e-3, "{a:?} {b:?}");
    }

    let (bodies, colliders) = (&bodies[..spinner], &colliders[..spinner + 1]);
    let count = bodies.len() as u32;
    let mut world = build(RobotScene { bodies, colliders, sleeping: Some(Sleeping::default()), ..scene });
    world.advance(150).unwrap();
    let activity = world.activity().unwrap().unwrap();
    assert_eq!((activity.awake, activity.asleep, activity.islands), (0, count, count));
    let rest = world.snapshot().unwrap();
    world.advance(20).unwrap();
    let later = world.snapshot().unwrap();
    assert_eq!(rest.state.bodies, later.state.bodies);
    assert_eq!(rest.contacts, later.contacts);
    world.apply_impulse(40, push).unwrap();
    world.advance(2).unwrap();
    assert!((1..5).contains(&world.activity().unwrap().unwrap().awake));
}

#[test]
fn a_full_pair_list_rejects_the_interval_and_reports_the_need() {
    let (bodies, colliders) = pyramid(18, 2);
    let mut world = build(RobotScene { settings: settings(4, -10.0), bodies: &bodies, colliders: &colliders, pair_capacity: 100, ..Default::default() });
    let state = world.advance_and_snapshot(60).unwrap().state;
    assert_eq!(state.status, WorldStatus::Rejected);
    // Nothing touches before the boxes have fallen by a few millimetres.
    assert!((1..8).contains(&state.completed_steps), "{}", state.completed_steps);
    let usage = world.pair_usage().unwrap().unwrap();
    assert!(usage.capacity == 100 && usage.active <= 100 && usage.peak >= 324, "{usage:?}");
}
