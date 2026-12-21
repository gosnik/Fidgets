use std::sync::OnceLock;

use fidgets_physics::{
    Body, Collider, ColliderShape, Constraint, ConstraintSettings, ConstraintState, DistanceSpring,
    Error, GearJoint, GpuContext, JointFeedbackDrive, MountedSpring, PointJoint, PositionMotor,
    RevoluteJoint, RobotGpuContext, RobotMicrostep, RobotScene, RobotWorld, Settings, WorldStatus,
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

const CPP_DT: f32 = 1.0 / 120.0;
const JOINTS: &str = include_str!("reference/joints.txt");

/// One scene from the retained C++ solver.
struct Reference {
    initial: Vec<Body>,
    arms: Vec<f32>,
    /// (kind, step, index, values)
    samples: Vec<(&'static str, u32, usize, Vec<f32>)>,
}

fn reference(name: &str) -> Reference {
    let mut result = Reference {
        initial: Vec::new(),
        arms: Vec::new(),
        samples: Vec::new(),
    };
    let lines = JOINTS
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
        match kind {
            "initial" => result.initial.push(body(&values)),
            "arm" => result.arms.push(values[0]),
            _ => result.samples.push((kind, step, index, values)),
        }
    }
    assert!(!result.initial.is_empty(), "no reference named {name}");
    result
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

fn settings(iterations: u32, gravity: f32) -> Settings {
    Settings {
        dt: CPP_DT,
        iterations,
        gravity: [0.0, 0.0, gravity],
    }
}

fn world(settings: Settings, bodies: &[Body], constraints: &[Constraint]) -> RobotWorld {
    RobotWorld::from_scene(
        context(),
        &RobotScene {
            settings,
            bodies,
            constraints,
            ..Default::default()
        },
    )
    .unwrap()
}

fn error(a: [f32; 3], b: [f32; 3]) -> f32 {
    Vec3::from(a).distance(Vec3::from(b))
}

/// Compare a scene with the C++ trajectory in the workgroup-local solver and,
/// with bystanders added, in the general one.
fn follow_reference(
    name: &str,
    iterations: u32,
    gravity: f32,
    tolerance: f32,
    build: impl Fn(&Reference) -> Vec<Constraint>,
) {
    let reference = reference(name);
    let constraints = build(&reference);
    for bystanders in [0, 20] {
        let mut bodies = reference.initial.clone();
        for index in 0..bystanders {
            bodies.push(Body::sphere([10.0 + index as f32, 0.0, 0.0], 0.1, 1.0));
        }
        let mut world = world(settings(iterations, gravity), &bodies, &constraints);
        let mut step = 0;
        for (kind, sample_step, index, values) in &reference.samples {
            world.advance(sample_step - step).unwrap();
            step = *sample_step;
            let label = format!("{name} {kind} {index} step {step} with {bystanders} bystanders");
            match *kind {
                "body" => {
                    let state = world.snapshot().unwrap().state;
                    assert_eq!(state.status, WorldStatus::Ready, "{label}");
                    let actual = state.bodies[*index];
                    let expected = body(values);
                    let turn = Quat::from_array(actual.orientation)
                        .dot(Quat::from_array(expected.orientation))
                        .abs();
                    let position = error(actual.position, expected.position);
                    let velocity = error(actual.linear_velocity, expected.linear_velocity);
                    let spin = error(actual.angular_velocity, expected.angular_velocity);
                    let near = position < tolerance
                        && turn > 1.0 - tolerance * tolerance.max(1.0e-3)
                        && velocity < 10.0 * tolerance
                        && spin < 30.0 * tolerance;
                    assert!(
                        near,
                        "{label}: position {position:e} turn {:e} velocity {velocity:e} spin {spin:e}",
                        1.0 - turn
                    );
                }
                "joint" => {
                    let state = world.constraint_states().unwrap()[*index];
                    let linear = error(state.linear_multiplier, three(values));
                    let angular = error(state.angular_multiplier, three(&values[3..]));
                    assert!(
                        linear < 30.0 * tolerance && angular < 30.0 * tolerance,
                        "{label}: linear {linear:e} angular {angular:e}"
                    );
                }
                "gear" => {
                    let state = world.constraint_states().unwrap().pop().unwrap();
                    for (actual, expected) in state.gear_angles.into_iter().zip(values) {
                        assert!(
                            (actual - expected).abs() < 5.0 * tolerance,
                            "{label}: {actual} {expected}"
                        );
                    }
                }
                "broke" => assert!(world.constraint_states().unwrap()[*index].broken, "{label}"),
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn ball_joint_follows_the_cpp_pendulum() {
    follow_reference("ball", 20, -10.0, 2.0e-3, |_| {
        vec![Constraint::Point(PointJoint::ball(
            [None, Some(0)],
            [[0.7, 0.1, 2.1], [-0.3, 0.1, 0.1]],
        ))]
    });
}

fn beam(
    reference: &Reference,
    linear: f32,
    angular: f32,
    fracture: f32,
    reach: f32,
) -> Vec<Constraint> {
    vec![Constraint::Point(PointJoint {
        linear_stiffness: linear,
        angular_stiffness: angular,
        torque_arm: reference.arms[0],
        fracture,
        ..PointJoint::ball([Some(0), Some(1)], [[reach, 0.0, 0.0], [-0.3, 0.0, 0.0]])
    })]
}

#[test]
fn compliant_joint_follows_the_cpp_beam() {
    follow_reference("soft", 20, -10.0, 1.0e-3, |r| {
        beam(r, 400.0, 3.0, f32::INFINITY, 0.5)
    });
}

#[test]
fn weld_follows_the_cpp_cantilever() {
    follow_reference("weld", 20, -10.0, 1.0e-4, |r| {
        let weld = PointJoint::weld(
            [Some(0), Some(1)],
            [[0.25, 0.0, 0.0], [-0.3, 0.0, 0.0]],
            &r.initial,
            r.arms[0],
        );
        vec![Constraint::Point(weld.unwrap())]
    });
}

#[test]
fn overloaded_weld_breaks_on_the_cpp_step() {
    let build = |r: &Reference| beam(r, f32::INFINITY, f32::INFINITY, 0.11, 0.25);
    follow_reference("fracture", 20, -10.0, 1.0e-3, build);
    let reference = reference("fracture");
    let broke = reference
        .samples
        .iter()
        .find(|sample| sample.0 == "broke")
        .unwrap()
        .1;
    let mut world = world(settings(20, -10.0), &reference.initial, &build(&reference));
    world.advance(broke - 1).unwrap();
    assert!(!world.constraint_states().unwrap()[0].broken);
    world.advance(1).unwrap();
    assert!(world.constraint_states().unwrap()[0].broken);
}

#[test]
fn distance_spring_follows_the_cpp_pendulum() {
    follow_reference("spring", 20, -10.0, 2.0e-3, |_| {
        vec![Constraint::Spring(DistanceSpring {
            bodies: [None, Some(0)],
            anchors: [[0.2, 0.1, 2.5], [-0.3, 0.1, 0.1]],
            stiffness: 30.0,
            rest_length: Some(0.6),
        })]
    });
}

#[test]
fn mounted_springs_follow_the_cpp_platform() {
    follow_reference("mounted", 20, -10.0, 5.0e-4, |_| {
        [[-0.3, -0.3], [0.3, -0.3], [-0.3, 0.3], [0.3, 0.3]]
            .map(|[x, y]| {
                Constraint::Mounted(MountedSpring {
                    bodies: [0, 1],
                    anchors: [[x, y, 0.1], [x, y, -0.1]],
                    axis: [0.0, 0.0, 1.0],
                    stiffness: 40.0,
                    rest_length: Some(0.9),
                    shear_stiffness: 25.0,
                    damping: 0.6,
                })
            })
            .to_vec()
    });
}

fn gears(bodies: &[Body]) -> Vec<Constraint> {
    let mut constraints = Vec::new();
    for (index, body) in bodies.iter().enumerate() {
        for z in [-0.1, 0.1] {
            let anchor = [body.position[0], body.position[1], z];
            constraints.push(Constraint::Point(PointJoint::ball(
                [None, Some(index)],
                [anchor, [0.0, 0.0, z]],
            )));
        }
    }
    constraints.push(Constraint::Gear(GearJoint {
        bodies: [0, 1],
        axes: [[0.0, 0.0, 1.0]; 2],
        ratio: 2.0,
    }));
    constraints
}

#[test]
fn gears_follow_the_cpp_pair() {
    follow_reference("gears", 40, 0.0, 2.0e-3, |r| gears(&r.initial));
}

#[test]
fn free_weld_follows_the_cpp_pair() {
    follow_reference("free_weld", 40, 0.0, 2.0e-3, |r| {
        let mut constraints = beam(r, f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.3);
        if let Constraint::Point(joint) = &mut constraints[0] {
            joint.anchors[1] = [-0.2, 0.0, 0.0];
        }
        constraints
    });
}

fn momentum(bodies: &[Body]) -> (Vec3, Vec3) {
    bodies
        .iter()
        .fold((Vec3::ZERO, Vec3::ZERO), |(linear, angular), body| {
            let p = Vec3::from(body.linear_velocity) / body.inverse_mass;
            let q = Quat::from_array(body.orientation);
            let spin = q
                * (Vec3::from(body.principal_inertia)
                    * (q.conjugate() * Vec3::from(body.angular_velocity)));
            (
                linear + p,
                angular + spin + Vec3::from(body.position).cross(p),
            )
        })
}

#[test]
fn internal_constraints_conserve_momentum() {
    let mut bodies: Vec<Body> = (0..4)
        .map(|i| Body::sphere([0.5 * i as f32, 0.0, 0.0], 0.2, 1.0 + 0.5 * i as f32))
        .collect();
    bodies[0].linear_velocity = [0.0, 1.0, 0.3];
    bodies[2].angular_velocity = [1.0, 2.0, 0.0];
    let anchors = [[0.25, 0.0, 0.0], [-0.25, 0.0, 0.0]];
    let constraints = [
        Constraint::Point(PointJoint::ball([Some(0), Some(1)], anchors)),
        Constraint::Point(PointJoint::weld([Some(1), Some(2)], anchors, &bodies, 0.5).unwrap()),
        Constraint::Spring(DistanceSpring {
            bodies: [Some(2), Some(3)],
            anchors,
            stiffness: 50.0,
            rest_length: Some(0.1),
        }),
    ];
    let before = momentum(&bodies);
    let mut world = world(settings(40, 0.0), &bodies, &constraints);
    world.advance(240).unwrap();
    let after = momentum(&world.snapshot().unwrap().state.bodies);
    assert!(before.0.distance(after.0) < 5.0e-3, "{before:?} {after:?}");
    assert!(before.1.distance(after.1) < 2.0e-2, "{before:?} {after:?}");
}

#[test]
fn gears_keep_their_ratio_over_many_turns() {
    let mut bodies = reference("gears").initial;
    bodies[0].angular_velocity = [0.0, 0.0, 20.0];
    bodies[1].angular_velocity = [0.0, 0.0, -10.0];
    let mut world = world(settings(20, 0.0), &bodies, &gears(&bodies));
    world.advance(600).unwrap();
    let [a, b] = world.constraint_states().unwrap()[4].gear_angles;
    assert!(a > 15.0 * std::f32::consts::TAU, "{a}");
    assert!((a + 2.0 * b).abs() < 5.0e-3, "{a} {b}");
    // Reset restarts the count from the restored orientations.
    world.reset(&bodies).unwrap();
    assert_eq!(
        world.constraint_states().unwrap()[4],
        ConstraintState {
            broken: false,
            linear_multiplier: [0.0; 3],
            angular_multiplier: [0.0; 3],
            gear_angles: [0.0; 2],
        }
    );
    world.advance(6).unwrap();
    let [a, _] = world.constraint_states().unwrap()[4].gear_angles;
    assert!((a - 1.0).abs() < 0.2, "{a}");
}

#[test]
fn bodies_collide_again_once_their_weld_breaks() {
    let capsule = |body| {
        Collider::new(
            Some(body),
            ColliderShape::Capsule {
                radius: 0.5,
                half_length: 0.0,
            },
        )
    };
    // Overlapping spheres: welded they stay put, broken they must separate.
    let bodies = [
        Body::sphere([0.0; 3], 0.5, 0.0),
        Body::sphere([0.0, 0.2, 0.9], 0.5, 1.0),
    ];
    let run = |fracture: f32| {
        let mut weld = PointJoint::weld(
            [Some(0), Some(1)],
            [[0.0; 3], [0.0, -0.2, -0.9]],
            &bodies,
            1.0,
        )
        .unwrap();
        weld.fracture = fracture;
        let mut world = RobotWorld::from_scene(
            context(),
            &RobotScene {
                settings: settings(20, -10.0),
                bodies: &bodies,
                colliders: &[capsule(0), capsule(1)],
                constraints: &[Constraint::Point(weld)],
                ..Default::default()
            },
        )
        .unwrap();
        world.advance(60).unwrap();
        let contacts = world.snapshot().unwrap();
        (world.constraint_states().unwrap()[0].broken, contacts)
    };
    let (broken, held) = run(1.0e6);
    assert!(!broken && held.contacts.is_empty());
    let sag = error(held.state.bodies[1].position, bodies[1].position);
    assert!(sag < 5.0e-3, "{sag}");
    let (broken, freed) = run(0.5);
    assert!(broken);
    let distance = Vec3::from(freed.state.bodies[1].position).length();
    assert!(
        distance > 0.98,
        "a broken weld must restore the contact: {distance}"
    );
}

fn hinge_chain() -> (Vec<Body>, Vec<RevoluteJoint>) {
    let mut bodies = vec![Body::sphere([0.0; 3], 0.1, 0.0)];
    let mut joints = Vec::new();
    for link in 0..6 {
        bodies.push(Body::sphere([0.3 * (link + 1) as f32, 0.0, 0.0], 0.1, 1.0));
        joints.push(RevoluteJoint {
            bodies: [link, link + 1],
            anchors: [[0.15, 0.0, 0.0], [-0.15, 0.0, 0.0]],
            axes: [[0.0, 1.0, 0.0]; 2],
            references: [[1.0, 0.0, 0.0]; 2],
            limits: [-3.0, 3.0],
            motor: PositionMotor {
                target: 0.0,
                stiffness: 4000.0,
                damping: 200.0,
                max_torque: 1.0e4,
            },
        });
    }
    (bodies, joints)
}

#[test]
fn warm_starting_tightens_a_loaded_chain() {
    let (bodies, joints) = hinge_chain();
    let run = |factor: Option<f32>| {
        let scene = RobotScene {
            settings: settings(4, -10.0),
            bodies: &bodies,
            joints: &joints,
            constraint_settings: ConstraintSettings {
                revolute_warm_start: factor.unwrap_or(0.0),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut world = match factor {
            Some(_) => RobotWorld::from_scene(context(), &scene).unwrap(),
            None => RobotWorld::new(context(), scene.settings, &bodies, &[], &joints, &[]).unwrap(),
        };
        world.advance(240).unwrap();
        world.snapshot().unwrap().state.bodies
    };
    let gap = |bodies: &[Body]| {
        joints.iter().fold(0.0f32, |worst, joint| {
            let point = |side: usize| {
                let body = bodies[joint.bodies[side]];
                Vec3::from(body.position)
                    + Quat::from_array(body.orientation) * Vec3::from(joint.anchors[side])
            };
            worst.max(point(0).distance(point(1)))
        })
    };
    let cold = run(None);
    assert_eq!(
        cold,
        run(Some(0.0)),
        "an unused option must not change a world"
    );
    let warm = run(Some(0.85));
    assert!(
        gap(&warm) < 0.25 * gap(&cold),
        "warm {} cold {}",
        gap(&warm),
        gap(&cold)
    );
}

#[test]
fn constraints_combine_with_revolute_joints_and_microsteps() {
    let (mut bodies, joints) = hinge_chain();
    // Hold the chain tip with a ball joint so both kinds share the solve.
    let tip = bodies.len() - 1;
    let anchor = [bodies[tip].position[0] + 0.15, 0.0, 0.0];
    bodies.push(Body::sphere([0.0, 3.0, 0.0], 0.1, 1.0));
    let constraints = [
        Constraint::Point(PointJoint::ball(
            [None, Some(tip)],
            [anchor, [0.15, 0.0, 0.0]],
        )),
        Constraint::Spring(DistanceSpring {
            bodies: [None, Some(tip + 1)],
            anchors: [[0.0, 3.0, 1.0], [0.0; 3]],
            stiffness: 40.0,
            rest_length: None,
        }),
    ];
    let scene = RobotScene {
        settings: settings(12, -10.0),
        bodies: &bodies,
        joints: &joints,
        constraints: &constraints,
        ..Default::default()
    };
    let drives = vec![
        JointFeedbackDrive {
            stiffness: 2.0,
            damping: 0.05,
            max_torque: 100.0,
            max_correction: 100.0,
            ..Default::default()
        };
        joints.len()
    ];
    let mut plain = RobotWorld::from_scene(context(), &scene).unwrap();
    for (joint, drive) in drives.iter().enumerate() {
        plain.set_joint_feedback(joint, *drive).unwrap();
    }
    plain.advance(25).unwrap();
    let accepted = plain.snapshot().unwrap();
    assert_eq!(accepted.state.status, WorldStatus::Ready);
    let expected = accepted.state.bodies;
    let point = Vec3::from(expected[tip].position)
        + Quat::from_array(expected[tip].orientation) * Vec3::new(0.15, 0.0, 0.0);
    // The straight chain pulls hard on its pin. Without it the tip falls 0.2 m.
    assert!(point.distance(Vec3::from(anchor)) < 2.0e-2, "{point}");
    let z = expected[tip + 1].position[2];
    assert!(z < -0.1, "{z}");

    let mut batched = RobotWorld::from_scene(context(), &scene).unwrap();
    let wrenches = vec![([0.0; 3], [0.0; 3]); bodies.len()];
    let frames: [_; 5] = core::array::from_fn(|_| RobotMicrostep {
        drives: &drives,
        wrenches: &wrenches,
    });
    for _ in 0..4 {
        batched.advance_microsteps_and_snapshot(&frames).unwrap();
    }
    let (last, _) = batched.advance_microsteps_and_snapshot(&frames).unwrap();
    assert_eq!(last.state.bodies, expected);
    assert_eq!(
        batched.constraint_states().unwrap(),
        plain.constraint_states().unwrap()
    );
}

#[test]
fn a_rejected_step_keeps_the_constraint_history() {
    let reference = reference("ball");
    let constraint = Constraint::Point(PointJoint::ball(
        [None, Some(0)],
        [[0.7, 0.1, 2.1], [-0.3, 0.1, 0.1]],
    ));
    let mut world = world(settings(20, -10.0), &reference.initial, &[constraint]);
    world.advance(30).unwrap();
    let before = world.constraint_states().unwrap();
    assert!(Vec3::from(before[0].linear_multiplier).length() > 0.1);
    // A turn beyond half a radian in one interval is refused.
    world.set_wrench(0, [0.0; 3], [1.0e4, 0.0, 0.0]).unwrap();
    world.advance(1).unwrap();
    assert_ne!(world.snapshot().unwrap().state.status, WorldStatus::Ready);
    assert_eq!(world.constraint_states().unwrap(), before);
}

#[test]
fn invalid_constraints_are_refused() {
    let bodies = [
        Body::sphere([0.0; 3], 0.1, 0.0),
        Body::sphere([1.0, 0.0, 0.0], 0.1, 1.0),
    ];
    let refuse = |constraint: Constraint| {
        let scene = RobotScene {
            bodies: &bodies,
            constraints: &[constraint],
            ..Default::default()
        };
        assert!(matches!(
            RobotWorld::from_scene(context(), &scene),
            Err(Error::InvalidConstraint(0))
        ));
    };
    let ball = |a, b| PointJoint::ball([a, b], [[0.0; 3]; 2]);
    refuse(Constraint::Point(ball(Some(1), Some(1))));
    refuse(Constraint::Point(ball(Some(0), None)));
    refuse(Constraint::Point(ball(Some(0), Some(2))));
    refuse(Constraint::Point(PointJoint {
        linear_stiffness: -1.0,
        ..ball(None, Some(1))
    }));
    refuse(Constraint::Point(PointJoint {
        fracture: f32::NAN,
        ..ball(None, Some(1))
    }));
    refuse(Constraint::Gear(GearJoint {
        bodies: [0, 1],
        axes: [[0.0; 3]; 2],
        ratio: 1.0,
    }));
    refuse(Constraint::Mounted(MountedSpring {
        bodies: [1, 0],
        anchors: [[0.0; 3]; 2],
        axis: [0.0, 0.0, 1.0],
        stiffness: 1.0,
        rest_length: None,
        shear_stiffness: 1.0,
        damping: 0.0,
    }));
}
