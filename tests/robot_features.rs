use std::sync::OnceLock;

use fidgets_physics::{
    Body, Collider, ColliderShape, Constraint, Error, GpuContext, Impulse, ImpulsePoint,
    PointJoint, RobotGpuContext, RobotScene, RobotWorld, Settings, Sleeping, WorldStatus,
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

const DT: f32 = 1.0 / 120.0;
const REFERENCE: &str = include_str!("reference/world.txt");
/// Bystanders push a world past the limit of the workgroup-local solver.
const WORLD_SIZES: [usize; 2] = [0, 20];

type Sample = (&'static str, u32, usize, Vec<f32>);

fn reference(name: &str) -> (Vec<Body>, Vec<Sample>) {
    let mut initial = Vec::new();
    let mut samples = Vec::new();
    let lines = REFERENCE
        .lines()
        .skip_while(|line| *line != format!("case {name}"))
        .skip(1)
        .take_while(|line| !line.starts_with("case"));
    for line in lines {
        let mut words = line.split(' ');
        let kind = words.next().unwrap();
        let step = words.next().unwrap().parse().unwrap();
        let index = words.next().unwrap().parse().unwrap();
        let values: Vec<f32> = words.map(|word| word.parse().unwrap()).collect();
        if kind == "initial" {
            initial.push(body(&values));
        } else {
            samples.push((kind, step, index, values));
        }
    }
    assert!(!initial.is_empty(), "no reference named {name}");
    (initial, samples)
}

fn three(values: &[f32]) -> [f32; 3] {
    values[..3].try_into().unwrap()
}

fn body(values: &[f32]) -> Body {
    let mass = values[13];
    Body {
        position: three(values),
        orientation: values[3..7].try_into().unwrap(),
        linear_velocity: three(&values[7..]),
        angular_velocity: three(&values[10..]),
        inverse_mass: if mass > 0.0 { mass.recip() } else { 0.0 },
        principal_inertia: if mass > 0.0 {
            three(&values[14..])
        } else {
            [0.0; 3]
        },
        ..Body::sphere([0.0; 3], 0.1, mass)
    }
}

fn settings(gravity: f32) -> Settings {
    Settings {
        dt: DT,
        iterations: 40,
        gravity: [0.0, 0.0, gravity],
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    Vec3::from(a).distance(Vec3::from(b))
}

fn assert_matches(actual: &Body, values: &[f32], tolerance: f32, label: &str) {
    let expected = body(values);
    let position = distance(actual.position, expected.position);
    let velocity = distance(actual.linear_velocity, expected.linear_velocity);
    let spin = distance(actual.angular_velocity, expected.angular_velocity);
    let turn = 2.0
        * (Quat::from_array(actual.orientation).inverse() * Quat::from_array(expected.orientation))
            .xyz()
            .length();
    assert!(
        position < tolerance
            && velocity < 10.0 * tolerance
            && turn < 10.0 * tolerance
            && spin < 30.0 * tolerance,
        "{label}: position {position:e} velocity {velocity:e} turn {turn:e} spin {spin:e}"
    );
}

fn with_bystanders(bodies: &[Body], count: usize) -> Vec<Body> {
    let mut bodies = bodies.to_vec();
    bodies.extend((0..count).map(|index| Body::sphere([50.0 + index as f32, 0.0, 0.0], 0.1, 1.0)));
    bodies
}

fn build(scene: RobotScene<'_>) -> RobotWorld {
    RobotWorld::from_scene(context(), &scene).unwrap()
}

fn ready(world: &mut RobotWorld) -> Vec<Body> {
    let state = world.snapshot().unwrap().state;
    assert_eq!(state.status, WorldStatus::Ready);
    state.bodies
}

fn cube(position: [f32; 3], half: f32, mass: f32) -> Body {
    Body {
        inverse_mass: if mass > 0.0 { mass.recip() } else { 0.0 },
        principal_inertia: [mass * half * half * 2.0 / 3.0; 3],
        ..Body::sphere(position, half, mass)
    }
}

fn cube_shape(body: Option<usize>, half: f32) -> Collider {
    Collider::new(
        body,
        ColliderShape::Box {
            half_extents: [half; 3],
        },
    )
}

/// A slab whose top face is at z = 0.
fn slab(body: Option<usize>) -> Collider {
    let mut slab = Collider::new(
        body,
        ColliderShape::Box {
            half_extents: [4.0, 4.0, 0.5],
        },
    );
    slab.center = [0.0, 0.0, -0.5];
    slab
}

#[test]
fn damping_and_scheduled_impulses_follow_cpp() {
    let (initial, samples) = reference("impulses");
    for bystanders in WORLD_SIZES {
        let bodies = with_bystanders(&initial, bystanders);
        let mut world = build(RobotScene {
            settings: settings(-10.0),
            bodies: &bodies,
            damping: 0.7,
            ..Default::default()
        });
        // Given out of order on purpose.
        let late = Impulse {
            linear: [0.05, 0.0, 0.0],
            point: ImpulsePoint::World([0.1, 0.2, 4.7]),
            ..Default::default()
        };
        world.schedule_impulse(30, 0, late).unwrap();
        let local = Impulse {
            linear: [0.02, 0.05, 0.1],
            point: ImpulsePoint::Local([0.2, 0.1, 0.0]),
            ..Default::default()
        };
        world.schedule_impulse(3, 0, local).unwrap();
        world
            .schedule_impulse(
                3,
                0,
                Impulse {
                    linear: [0.0, -0.03, 0.0],
                    ..Default::default()
                },
            )
            .unwrap();
        let mut step = 0;
        for (_, at, index, values) in &samples {
            world.advance(at - step).unwrap();
            step = *at;
            let bodies = ready(&mut world);
            assert_matches(
                &bodies[*index],
                values,
                2.0e-3,
                &format!("step {step} with {bystanders}"),
            );
        }
    }
}

/// The table must match the C++ pose. The rod is compared with the exact rigid
/// motion, because the C++ solver takes the table's first moves for an initial
/// joint error and lets the rod trail it by up to 0.1 rad.
#[test]
fn kinematic_turntable_carries_a_welded_rod() {
    let (initial, samples) = reference("turntable");
    let weld = Constraint::Point(PointJoint {
        angular_stiffness: f32::INFINITY,
        ..PointJoint::ball([Some(0), Some(1)], [[0.3, 0.0, 0.0], [-0.3, 0.0, 0.0]])
    });
    for bystanders in WORLD_SIZES {
        let bodies = with_bystanders(&initial, bystanders);
        let mut world = build(RobotScene {
            settings: settings(-10.0),
            bodies: &bodies,
            constraints: &[weld],
            kinematic_bodies: &[0],
            ..Default::default()
        });
        world
            .schedule_kinematic_velocity(60, 0, [0.0, 0.0, 0.5], [0.0, 0.0, 1.0])
            .unwrap();
        let mut step = 0;
        for (_, at, _, values) in samples.iter().filter(|sample| sample.2 == 0) {
            world.advance(at - step).unwrap();
            step = *at;
            let bodies = ready(&mut world);
            let label = format!("step {step} with {bystanders}");
            assert_matches(&bodies[0], values, 1.0e-5, &label);
            let late = step.saturating_sub(60) as f32 * DT;
            let angle = 2.0 * step.min(60) as f32 * DT + late;
            let expected = [0.6 * angle.cos(), 0.6 * angle.sin(), 0.5 * late];
            assert!(
                distance(bodies[1].position, expected) < 3.0e-3,
                "{label}: {:?} {expected:?}",
                bodies[1]
            );
            let rate = if step > 60 { 1.0 } else { 2.0 };
            assert!(
                (bodies[1].angular_velocity[2] - rate).abs() < 0.01,
                "{label}: {:?}",
                bodies[1]
            );
        }
    }
}

#[test]
fn angular_impulse_changes_angular_momentum_exactly() {
    let turn = Quat::from_rotation_y(0.7);
    let body = Body {
        orientation: turn.to_array(),
        principal_inertia: [0.5, 1.0, 2.0],
        ..Body::sphere([1.0, 2.0, 3.0], 0.1, 2.0)
    };
    let mut world = build(RobotScene {
        settings: settings(0.0),
        bodies: &[body],
        ..Default::default()
    });
    let impulse = Impulse {
        linear: [1.0, 0.0, 0.0],
        angular: [0.0, 0.0, 0.25],
        point: ImpulsePoint::World([1.0, 2.5, 3.0]),
    };
    world.apply_impulse(0, impulse).unwrap();
    world.advance(1).unwrap();
    let after = ready(&mut world)[0];
    // Moment of the push: (0, 0.5, 0) x (1, 0, 0) = (0, 0, -0.5).
    let q = Quat::from_array(after.orientation);
    let spin = q.inverse() * Vec3::from(after.angular_velocity);
    let momentum = q * (spin * Vec3::from(body.principal_inertia));
    assert!(
        momentum.distance(Vec3::new(0.0, 0.0, -0.25)) < 1.0e-3,
        "{momentum}"
    );
    assert!(distance(after.linear_velocity, [0.5, 0.0, 0.0]) < 1.0e-5);
}

#[test]
fn conveyor_drags_a_box_to_its_speed_and_a_fixed_belt_does_not() {
    let bodies = [cube([0.0; 3], 0.5, 0.0), cube([0.0, 0.0, 0.2], 0.2, 1.0)];
    let mut belt = bodies;
    belt[0].linear_velocity = [0.6, 0.0, 0.0];
    let colliders = [slab(Some(0)), cube_shape(Some(1), 0.2)];
    for bystanders in WORLD_SIZES {
        let belt = with_bystanders(&belt, bystanders);
        let scene = RobotScene {
            settings: settings(-10.0),
            bodies: &belt,
            colliders: &colliders,
            ..Default::default()
        };
        let mut moving = build(RobotScene {
            kinematic_bodies: &[0],
            ..scene
        });
        moving.advance(120).unwrap();
        let state = ready(&mut moving);
        assert!((state[0].position[0] - 0.6).abs() < 1.0e-3);
        assert!(
            (state[1].linear_velocity[0] - 0.6).abs() < 5.0e-3,
            "{:?}",
            state[1]
        );
        assert!((state[1].position[2] - 0.2).abs() < 5.0e-3);
        // mu = 0.5 and g = 10: slip ends after 0.12 s and costs 0.036 m.
        assert!(
            (state[1].position[0] - 0.564).abs() < 0.01,
            "{:?}",
            state[1]
        );
        // Without the switch a body of zero inverse mass stays where it is.
        let mut fixed = build(scene);
        fixed.advance(120).unwrap();
        let state = ready(&mut fixed);
        assert_eq!(state[0].position, [0.0; 3]);
        assert!(state[1].position[0].abs() < 1.0e-3);
    }
}

#[test]
fn collision_groups_override_masks_but_not_exclusions() {
    let bodies = [cube([0.0, 0.0, 0.2], 0.2, 1.0)];
    let falls = |mask: u32, groups: &[i32]| {
        let mut colliders = [slab(None), cube_shape(Some(0), 0.2)];
        colliders[1].collision_mask = mask;
        let mut world = build(RobotScene {
            settings: settings(-10.0),
            bodies: &bodies,
            colliders: &colliders,
            collision_groups: groups,
            ..Default::default()
        });
        world.advance(60).unwrap();
        ready(&mut world)[0].position[2] < 0.0
    };
    assert!(!falls(u32::MAX, &[]));
    assert!(falls(u32::MAX, &[-2, -2]));
    assert!(!falls(u32::MAX, &[-2, -3]));
    assert!(falls(0, &[]));
    assert!(!falls(0, &[4, 4]));
    assert!(falls(0, &[4, 5]));

    let pair = [cube([0.0; 3], 0.2, 1.0), cube([0.3, 0.0, 0.0], 0.2, 1.0)];
    let mut world = build(RobotScene {
        settings: settings(0.0),
        bodies: &pair,
        colliders: &[cube_shape(Some(0), 0.2), cube_shape(Some(1), 0.2)],
        collision_groups: &[1, 1],
        disabled_body_pairs: &[[0, 1]],
        ..Default::default()
    });
    assert!(world.advance_and_snapshot(5).unwrap().contacts.is_empty());
}

#[test]
fn rejected_intervals_subdivide_like_cpp() {
    let (initial, samples) = reference("subdivided");
    for bystanders in WORLD_SIZES {
        let bodies = with_bystanders(&initial, bystanders);
        let mut world = build(RobotScene {
            settings: settings(0.0),
            bodies: &bodies,
            max_step_halvings: 3,
            ..Default::default()
        });
        let mut step = 0;
        for (kind, at, index, values) in &samples {
            world.advance(at - step).unwrap();
            step = *at;
            if *kind == "report" {
                let report = world.step_report().unwrap();
                assert_eq!(report.subdivision_level, values[0] as u32);
                assert_eq!((report.attempts, report.restarts), (2, step));
            } else {
                let snapshot = world.snapshot().unwrap().state;
                assert_eq!(snapshot.completed_steps, step);
                assert_matches(
                    &snapshot.bodies[*index],
                    values,
                    2.0e-3,
                    &format!("step {step}"),
                );
            }
        }
    }
}

/// Every interval is halved because of a fast spinner. The stack beside it must
/// then move exactly as in a world with half the step and no retries.
#[test]
fn a_halved_interval_equals_two_half_steps() {
    let mut bodies = vec![Body {
        angular_velocity: [0.0, 0.0, 80.0],
        ..cube([9.0, 0.0, 9.0], 0.1, 1.0)
    }];
    let mut colliders = vec![slab(None)];
    for level in 0..3 {
        bodies.push(cube(
            [0.05 * level as f32, 0.0, 0.21 + 0.41 * level as f32],
            0.2,
            1.0,
        ));
        colliders.push(cube_shape(Some(level + 1), 0.2));
    }
    for bystanders in WORLD_SIZES {
        let bodies = with_bystanders(&bodies, bystanders);
        let scene = RobotScene {
            settings: settings(-10.0),
            bodies: &bodies,
            colliders: &colliders,
            ..Default::default()
        };
        let mut halved = build(RobotScene {
            max_step_halvings: 1,
            ..scene
        });
        let mut fine = build(RobotScene {
            settings: Settings {
                dt: 0.5 * DT,
                ..scene.settings
            },
            ..scene
        });
        let push = Impulse {
            linear: [0.3, 0.0, 0.0],
            ..Default::default()
        };
        halved.schedule_impulse(20, 1, push).unwrap();
        fine.schedule_impulse(40, 1, push).unwrap();
        let halved_state = halved.advance_and_snapshot_averaged_contacts(40).unwrap();
        let fine_state = fine.advance_and_snapshot_averaged_contacts(80).unwrap();
        assert_eq!(halved.step_report().unwrap().restarts, 40);
        assert_eq!(halved_state.state.completed_steps, 40);
        for (a, b) in halved_state
            .state
            .bodies
            .iter()
            .zip(&fine_state.state.bodies)
        {
            assert!(distance(a.position, b.position) < 1.0e-5, "{a:?} {b:?}");
            assert!(
                distance(a.linear_velocity, b.linear_velocity) < 1.0e-3,
                "{a:?} {b:?}"
            );
        }
        let load = |contacts: &[fidgets_physics::ContactSample]| {
            contacts
                .iter()
                .filter(|c| c.bodies.contains(&None))
                .map(|c| c.normal_force)
                .sum::<f32>()
        };
        let (a, b) = (load(&halved_state.contacts), load(&fine_state.contacts));
        assert!(b > 20.0 && (a - b).abs() < 0.01 * b, "{a} {b}");
    }
}

#[test]
fn a_rejected_interval_restores_everything_including_its_commands() {
    for (halvings, bystanders) in [(0, 0), (2, 0), (2, 20)] {
        let bodies = with_bystanders(
            &[Body {
                linear_velocity: [0.0, 0.0, 1.0],
                ..Body::sphere([0.0; 3], 0.1, 1.0)
            }],
            bystanders,
        );
        let mut world = build(RobotScene {
            settings: settings(0.0),
            bodies: &bodies,
            max_step_halvings: halvings,
            ..Default::default()
        });
        world.advance(4).unwrap();
        let before = ready(&mut world);
        // Each impulse is in range but together they exceed the velocity limit.
        for _ in 0..2 {
            world
                .apply_impulse(
                    0,
                    Impulse {
                        linear: [9.0e5, 0.0, 0.0],
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        world.advance(3).unwrap();
        let state = world.snapshot().unwrap().state;
        assert_eq!(state.status, WorldStatus::Rejected);
        assert_eq!(state.completed_steps, 4);
        assert_eq!(state.bodies, before);
        world.reset(&bodies).unwrap();
        world.advance(4).unwrap();
        assert_eq!(ready(&mut world), before);
    }
}

fn stack(count: usize) -> (Vec<Body>, Vec<Collider>) {
    let mut colliders = vec![slab(None)];
    let bodies = (0..count)
        .map(|level| {
            colliders.push(cube_shape(Some(level), 0.2));
            cube([0.0, 0.0, 0.2 + 0.4 * level as f32], 0.2, 1.0)
        })
        .collect();
    (bodies, colliders)
}

/// Box stacks keep swaying by a few cm/s, which these limits ignore.
const STACK_SLEEP: Sleeping = Sleeping {
    linear_velocity: 0.2,
    angular_velocity: 0.5,
    delay: 0.5,
};

#[test]
fn a_resting_stack_sleeps_and_an_impulse_wakes_the_whole_island() {
    for bystanders in WORLD_SIZES {
        let (mut bodies, mut colliders) = stack(3);
        // A separate resting box must stay asleep when the stack is hit.
        bodies.push(cube([2.0, 0.0, 0.2], 0.2, 1.0));
        colliders.push(cube_shape(Some(3), 0.2));
        for index in 0..bystanders {
            let place = [
                -3.0 + 0.6 * (index % 10) as f32,
                -3.0 + 0.6 * (index / 10) as f32,
                0.2,
            ];
            colliders.push(cube_shape(Some(bodies.len()), 0.2));
            bodies.push(cube(place, 0.2, 1.0));
        }
        let count = bodies.len() as u32;
        let mut world = build(RobotScene {
            settings: settings(-10.0),
            bodies: &bodies,
            colliders: &colliders,
            sleeping: Some(STACK_SLEEP),
            ..Default::default()
        });
        world.advance(30).unwrap();
        let early = world.activity().unwrap().unwrap();
        assert_eq!(
            (early.awake, early.asleep),
            (count, 0),
            "the delay is 60 steps"
        );
        world.advance(150).unwrap();
        let activity = world.activity().unwrap().unwrap();
        assert_eq!(
            (activity.awake, activity.asleep, activity.islands),
            (0, count, count - 2)
        );
        let asleep = world.snapshot().unwrap();
        assert!(asleep
            .state
            .bodies
            .iter()
            .all(|body| body.linear_velocity == [0.0; 3]));
        world.advance(100).unwrap();
        let later = world.snapshot().unwrap();
        assert_eq!(later.state.bodies, asleep.state.bodies);
        assert_eq!(later.contacts, asleep.contacts);
        assert!(!later.contacts.is_empty());

        world
            .apply_impulse(
                2,
                Impulse {
                    linear: [0.0, 0.0, 0.5],
                    ..Default::default()
                },
            )
            .unwrap();
        world.advance(1).unwrap();
        let activity = world.activity().unwrap().unwrap();
        assert_eq!((activity.awake, activity.asleep), (3, count - 3));
        world.advance(400).unwrap();
        let settled = ready(&mut world);
        for (body, start) in settled.iter().zip(&bodies) {
            assert!(distance(body.position, start.position) < 0.01, "{body:?}");
        }
        assert_eq!(world.activity().unwrap().unwrap().awake, 0);
    }
}

#[test]
fn a_falling_body_and_a_starting_belt_wake_sleepers() {
    let mut bodies = vec![cube([0.0; 3], 0.5, 0.0), cube([0.0, 0.0, 0.2], 0.2, 1.0)];
    bodies.push(cube([0.0, 0.0, 9.0], 0.2, 1.0));
    let colliders = [
        slab(Some(0)),
        cube_shape(Some(1), 0.2),
        cube_shape(Some(2), 0.2),
    ];
    let mut world = build(RobotScene {
        settings: settings(-10.0),
        bodies: &bodies,
        colliders: &colliders,
        kinematic_bodies: &[0],
        sleeping: Some(STACK_SLEEP),
        ..Default::default()
    });
    // The drop of 8.4 m takes 1.296 s, or 155.5 steps.
    world.advance(150).unwrap();
    let activity = world.activity().unwrap().unwrap();
    assert_eq!((activity.awake, activity.asleep), (1, 1));
    world.advance(10).unwrap();
    assert_eq!(world.activity().unwrap().unwrap().awake, 2);
    world.advance(600).unwrap();
    assert_eq!(world.activity().unwrap().unwrap().asleep, 2);
    let rest = ready(&mut world);
    world
        .set_kinematic_velocity(0, [0.5, 0.0, 0.0], [0.0; 3])
        .unwrap();
    world.advance(120).unwrap();
    assert_eq!(
        world.activity().unwrap().unwrap().awake,
        2,
        "a moving belt keeps its load awake"
    );
    let moved = ready(&mut world);
    assert!(
        (moved[1].linear_velocity[0] - 0.5).abs() < 0.02,
        "{:?}",
        moved[1]
    );
    assert!(moved[1].position[0] - rest[1].position[0] > 0.4);
}

#[test]
fn a_joint_connects_sleeping_bodies_and_gravity_edits_wake_them() {
    let bodies = [
        cube([0.0, 0.0, 0.0], 0.1, 1.0),
        cube([0.0, 0.0, -0.5], 0.1, 1.0),
    ];
    let joints = [
        Constraint::Point(PointJoint::ball(
            [None, Some(0)],
            [[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]],
        )),
        Constraint::Point(PointJoint::ball(
            [Some(0), Some(1)],
            [[0.0, 0.0, -0.25], [0.0, 0.0, 0.25]],
        )),
    ];
    for bystanders in WORLD_SIZES {
        let bodies = with_bystanders(&bodies, bystanders);
        let mut world = build(RobotScene {
            settings: settings(-10.0),
            bodies: &bodies,
            constraints: &joints,
            sleeping: Some(Sleeping::default()),
            ..Default::default()
        });
        world.advance(200).unwrap();
        let activity = world.activity().unwrap().unwrap();
        // Free bystanders fall and stay awake.
        assert_eq!((activity.asleep, activity.awake), (2, bystanders as u32));
        let force = world.constraint_states().unwrap()[0].linear_multiplier;
        assert!((Vec3::from(force).length() - 20.0).abs() < 0.2, "{force:?}");
        world.set_gravity([10.0, 0.0, 0.0]).unwrap();
        world.advance(20).unwrap();
        assert_eq!(world.activity().unwrap().unwrap().asleep, 0);
        assert!(ready(&mut world)[1].position[0] > 0.05);
    }
}

#[test]
fn invalid_features_are_refused() {
    let bodies = [
        Body::sphere([0.0; 3], 0.1, 1.0),
        Body::sphere([1.0, 0.0, 0.0], 0.1, 0.0),
    ];
    let scene = RobotScene {
        settings: settings(0.0),
        bodies: &bodies,
        ..Default::default()
    };
    let refused = |scene: RobotScene<'_>| RobotWorld::from_scene(context(), &scene).is_err();
    assert!(refused(RobotScene {
        kinematic_bodies: &[0],
        ..scene
    }));
    assert!(refused(RobotScene {
        kinematic_bodies: &[2],
        ..scene
    }));
    assert!(refused(RobotScene {
        collision_groups: &[1],
        ..scene
    }));
    assert!(refused(RobotScene {
        damping: -1.0,
        ..scene
    }));
    assert!(refused(RobotScene {
        damping: f32::NAN,
        ..scene
    }));
    assert!(refused(RobotScene {
        max_step_halvings: 9,
        ..scene
    }));
    assert!(refused(RobotScene {
        sleeping: Some(Sleeping {
            delay: 0.0,
            ..Default::default()
        }),
        ..scene
    }));

    let mut world = build(scene);
    let push = Impulse {
        linear: [1.0, 0.0, 0.0],
        ..Default::default()
    };
    assert!(matches!(
        world.apply_impulse(1, push),
        Err(Error::InvalidBody(1))
    ));
    assert!(matches!(
        world.apply_impulse(7, push),
        Err(Error::InvalidBody(7))
    ));
    assert!(world.set_kinematic_velocity(1, [0.0; 3], [0.0; 3]).is_err());
    assert!(world
        .apply_impulse(
            0,
            Impulse {
                angular: [f32::NAN; 3],
                ..push
            }
        )
        .is_err());
    assert!(world.set_damping(f32::INFINITY).is_err());
    world.advance(5).unwrap();
    assert!(world.schedule_impulse(4, 0, push).is_err());
    world.schedule_impulse(5, 0, push).unwrap();
    world.advance(1).unwrap();
    assert_eq!(ready(&mut world)[0].linear_velocity, [1.0, 0.0, 0.0]);
    assert_eq!(world.activity().unwrap(), None);
}
