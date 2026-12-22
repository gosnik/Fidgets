//! The Box3D world by itself, after `archive/tests/box3d_tests.cpp`.
#![cfg(feature = "box3d")]

use fidgets_app::{
    box3d::Box3dWorld,
    geometry::Pose,
    toy::{Rig, Toy},
};
use fidgets_physics::{
    cpu::{BodyDesc, GrainDesc, Motion, PointSpace, Quat, Shape, Vec3},
    scene::{Scene, SceneConstraint, SceneImpulse, SceneVelocity},
};

fn ball(position: Vec3) -> (String, BodyDesc) {
    let desc = BodyDesc {
        shape: Shape::Sphere,
        size: Vec3::splat(0.4),
        density: 2.0,
        position,
        ..BodyDesc::default()
    };
    (String::new(), desc)
}

fn impulse(step: u64) -> SceneImpulse {
    SceneImpulse { body: 0, step, impulse: Vec3::X, point: Vec3::ZERO, space: PointSpace::World }
}

/// One weightless ball.
fn scene() -> Scene {
    let mut scene = Scene { bodies: vec![ball(Vec3::ZERO)], ..Scene::default() };
    scene.world.gravity = 0.0;
    scene.world.damping = 0.0;
    scene.world.timestep = 1.0 / 120.0;
    scene
}

fn joint(a: Option<u32>, b: u32, linear: f32, angular: f32) -> SceneConstraint {
    SceneConstraint::Joint {
        a,
        b,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        linear_stiffness: linear,
        angular_stiffness: angular,
        gear_ratio: 0.0,
    }
}

fn spring(a: Option<u32>, b: u32, stiffness: f32, shear: f32) -> SceneConstraint {
    SceneConstraint::Spring {
        a,
        b,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        stiffness,
        rest_length: None,
        shear_stiffness: shear,
        damping: 0.0,
    }
}

fn new(scene: &Scene) -> Box3dWorld {
    Box3dWorld::new(scene, false).unwrap()
}

#[test]
fn impulses_apply_once_at_their_step() {
    let mass = 2.0 * std::f32::consts::PI * 0.4f32.powi(3) / 6.0;
    let mut scene = scene();
    scene.impulses = vec![impulse(2), impulse(0)];
    let mut world = new(&scene);
    for expected in [1.0, 1.0, 2.0, 2.0] {
        world.step();
        let speed = world.state(0).velocity.x * mass;
        assert!((speed - expected).abs() < 1e-3, "{speed} {expected}");
    }
    world.kick(0, Vec3::Y, Vec3::Z);
    let state = world.state(0);
    assert!((state.velocity.y - 1.0).abs() < 1e-5 && (state.angular_velocity.z - 1.0).abs() < 1e-5);
}

#[test]
fn kinematic_bodies_follow_their_commands() {
    let mut scene = scene();
    scene.bodies[0].1.motion = Motion::Kinematic;
    let command = |step, x: f32| SceneVelocity {
        body: 0,
        step,
        velocity: Vec3::X * x,
        angular_velocity: Vec3::ZERO,
    };
    scene.velocities = vec![command(60, -2.0), command(0, 1.0)];
    let mut world = new(&scene);
    for (steps, expected) in [(60, 0.5), (60, -0.5)] {
        for _ in 0..steps {
            world.step();
        }
        let x = world.pose(0).position.x;
        assert!((x - expected).abs() < 1e-4, "{x} {expected}");
    }
}

#[test]
fn a_grab_carries_a_body_until_released() {
    let mut world = new(&scene());
    world.set_pose(0, Pose { position: Vec3::new(1.0, 2.0, 3.0), rotation: Quat::IDENTITY });
    assert!(world.begin_grab(0, Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0)));
    let target = Vec3::new(2.0, 2.0, 3.0);
    for step in 1..=60 {
        world.move_grab(Vec3::new(1.0 + step as f32 / 60.0, 2.0, 3.0));
        world.step();
    }
    for _ in 0..60 {
        world.step();
    }
    assert!(world.pose(0).position.distance(target) < 0.01);
    world.release_grab();
    world.kick(0, Vec3::Y, Vec3::ZERO);
    for _ in 0..60 {
        world.step();
    }
    assert!(world.pose(0).position.y > 2.4);

    let mut fixed = scene();
    fixed.bodies[0].1.motion = Motion::Fixed;
    assert!(!new(&fixed).begin_grab(0, Vec3::ZERO, Vec3::ZERO));
}

#[test]
fn a_spring_swings_at_its_frequency() {
    let mut scene = scene();
    scene.bodies[0].1.position = Vec3::X * 1.2;
    let mass = 2.0 * std::f32::consts::PI * 0.4f32.powi(3) / 6.0;
    // One swing per second about a length of one.
    let stiffness = mass * (2.0 * std::f32::consts::PI).powi(2);
    let mut link = spring(None, 0, stiffness, 0.0);
    if let SceneConstraint::Spring { rest_length, .. } = &mut link {
        *rest_length = Some(1.0);
    }
    scene.constraints = vec![link];
    let mut world = new(&scene);
    let x: Vec<_> = (0..120)
        .map(|_| {
            world.step();
            world.pose(0).position.x
        })
        .collect();
    let lowest = (0..120).min_by(|a, b| x[*a].total_cmp(&x[*b])).unwrap();
    assert!((55..=65).contains(&lowest), "lowest after {lowest} steps");
    assert!(x[lowest] < 0.85, "{}", x[lowest]);
}

#[test]
fn constraints_hold_filter_and_let_go() {
    let mut scene = scene();
    scene.world.gravity = -4.0;
    scene.bodies = vec![ball(Vec3::ZERO), ball(Vec3::Z * 3.0)];
    scene.bodies[0].1.motion = Motion::Fixed;
    // Between fixed ends this does nothing but keeps its number.
    scene.constraints = vec![joint(None, 0, f32::INFINITY, 0.0), joint(Some(0), 1, 0.0, 0.0)];
    let fall = |world: &mut Box3dWorld| {
        for _ in 0..240 {
            world.step();
        }
        world.pose(1).position.z
    };
    // The filter lets it fall through, and without it the ball lands.
    let mut world = new(&scene);
    assert!(fall(&mut world) < -3.0);
    let mut world = new(&scene);
    world.remove_constraint(1);
    world.remove_constraint(1);
    assert!((fall(&mut world) - 0.4).abs() < 0.02);

    let mut hang = joint(None, 1, f32::INFINITY, f32::INFINITY);
    if let SceneConstraint::Joint { anchor_a, .. } = &mut hang {
        *anchor_a = Vec3::Z * 3.0;
    }
    scene.constraints = vec![hang];
    let mut world = new(&scene);
    assert!((fall(&mut world) - 3.0).abs() < 0.01);
    world.remove_constraint(0);
    assert!(fall(&mut world) < 1.0);
}

#[test]
fn added_bodies_share_the_damping_and_rotations_are_normalized() {
    let mut scene = scene();
    scene.world.damping = 4.0;
    scene.bodies[0].1.rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 2.0);
    let mut world = new(&scene);
    assert!((world.pose(0).rotation.w - 1.0).abs() < 1e-6);
    let mut second = ball(Vec3::Y * 5.0).1;
    second.velocity = Vec3::X;
    let added = world.add_body(&second).unwrap();
    assert_eq!((added, world.body_count()), (1, 2));
    for _ in 0..120 {
        world.step();
    }
    let speed = world.state(1).velocity.x;
    assert!((speed - (-4.0f32).exp()).abs() < 0.005, "{speed}");
    second.density = 0.0;
    assert!(world.add_body(&second).is_err());
}

#[test]
fn unsupported_scenes_are_named() {
    let reject = |change: &dyn Fn(&mut Scene), word: &str| {
        let mut scene = scene();
        change(&mut scene);
        let error = Box3dWorld::new(&scene, true).err().expect(word);
        assert!(error.contains(word), "{error}");
    };
    Box3dWorld::supported(&scene()).unwrap();
    reject(&|s| s.grains.push((String::new(), GrainDesc::default())), "grains");
    let gear = SceneConstraint::Joint {
        a: None,
        b: 0,
        anchor_a: Vec3::ZERO,
        anchor_b: Vec3::ZERO,
        linear_stiffness: f32::INFINITY,
        angular_stiffness: 0.0,
        gear_ratio: 2.0,
    };
    reject(&|s| s.constraints.push(gear), "gear");
    reject(&|s| s.constraints.push(spring(None, 0, 1.0, 1.0)), "axial");
    reject(&|s| s.constraints.push(joint(None, 0, 0.0, 10.0)), "partially-soft");
    reject(&|s| s.constraints.push(joint(None, 0, 10.0, 0.0)), "partially-soft");
    reject(&|s| s.constraints.push(joint(Some(0), 0, 1.0, 1.0)), "distinct");
    reject(&|s| s.constraints.push(spring(Some(0), 0, 1.0, 0.0)), "distinct");
    reject(&|s| s.constraints.push(joint(None, 3, 1.0, 1.0)), "missing");
    reject(&|s| s.world.timestep = 5e-324, "world");
    reject(&|s| s.world.timestep = f64::MAX, "world");
    reject(&|s| s.bodies[0].1.size.x = 1.0, "diameters");
    reject(&|s| s.impulses.push(SceneImpulse { body: 1, ..impulse(0) }), "impulse");
    let velocity =
        SceneVelocity { body: 0, step: 0, velocity: Vec3::ZERO, angular_velocity: Vec3::ZERO };
    reject(&|s| s.velocities.push(velocity), "kinematic");
}

#[test]
fn a_toy_switches_solvers_and_back() {
    let mut toy = Toy::new(Rig::SharedAssemblies);
    toy.set_box3d(true);
    assert_eq!(toy.fault, None);
    let poses = |toy: &Toy| -> Vec<_> { (0..toy.body_count()).map(|b| toy.pose(b)).collect() };
    let start = poses(&toy);
    for _ in 0..12 {
        toy.advance(1.0 / 120.0, false);
    }
    let moved = poses(&toy);
    assert!(start.iter().zip(&moved).any(|(a, b)| a.position.distance(b.position) > 1e-4));
    toy.advance(1.0, true);
    let paused = poses(&toy);
    assert!(moved.iter().zip(&paused).all(|(a, b)| a.position == b.position));
    toy.drop_ball(1.0);
    assert_eq!(toy.body_count(), start.len() + 1);
    toy.advance(1.0 / 30.0, false);
    toy.reset();
    assert!(toy.uses_box3d() && toy.fault.is_none() && toy.body_count() == start.len());
    toy.set_box3d(false);
    toy.advance(1.0 / 30.0, false);
    assert!(!toy.uses_box3d() && toy.fault.is_none());
}

#[test]
fn a_still_world_falls_asleep() {
    let mut scene = scene();
    scene.world.gravity = -4.0;
    let mut floor = ball(Vec3::NEG_Z);
    floor.1.shape = Shape::Box;
    floor.1.size = Vec3::new(9.0, 9.0, 1.0);
    floor.1.motion = Motion::Fixed;
    scene.bodies.push(floor);
    let mut asleep = Box3dWorld::new(&scene, true).unwrap();
    let mut awake = new(&scene);
    for _ in 0..480 {
        asleep.step();
        awake.step();
    }
    assert_eq!((asleep.awake_count(), awake.awake_count()), (0, 1));
}
