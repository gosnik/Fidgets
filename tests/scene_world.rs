//! Scenes on the GPU against the same scenes on the CPU.

use std::sync::OnceLock;

use fidgets_physics::{
    cpu::{BodyDesc, Motion, PointSpace, Quat, Shape, Vec3},
    scene::{Scene, SceneImpulse, SceneVelocity},
    GpuContext, RobotGpuContext, SceneWorld, Viewer, WorldStatus,
};

fn context() -> &'static RobotGpuContext {
    static CONTEXT: OnceLock<RobotGpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        let base = pollster::block_on(GpuContext::request()).unwrap().0;
        pollster::block_on(RobotGpuContext::new(&base)).unwrap()
    })
}

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

fn scene(path: &str) -> Scene {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    Scene::read(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn recipe(name: &str) -> Scene {
    scene(&format!("tests/reference/recipes/{name}.fscene"))
}

/// Positions of bodies, nodes, grains, material points and points of the bodies
/// on both.
fn both(scene: &Scene, steps: u32) -> [Vec<Vec3>; 2] {
    let mut cpu = scene.instantiate().unwrap();
    let mut gpu = SceneWorld::new(context(), scene).unwrap();
    gpu.advance(steps).unwrap();
    for _ in 0..steps {
        cpu.world.step().unwrap();
    }
    let snapshot = gpu.world.snapshot().unwrap();
    assert_eq!((snapshot.status, snapshot.failure), (WorldStatus::Ready, None));
    assert_eq!((snapshot.completed_steps, gpu.step_count().unwrap()), (steps, u64::from(steps)));
    let world = &cpu.world;
    let mut a: Vec<_> = cpu.bodies.iter().map(|id| world.body(*id).unwrap().position).collect();
    a.extend(cpu.meshes.iter().flat_map(|id| {
        world.mesh(*id).unwrap().nodes().iter().map(|node| node.position).collect::<Vec<_>>()
    }));
    a.extend(cpu.grains.iter().map(|id| world.grain(*id).unwrap().position));
    a.extend(cpu.materials.iter().flat_map(|id| {
        world.mpm(*id).unwrap().points().iter().map(|point| point.position).collect::<Vec<_>>()
    }));
    let mut b: Vec<Vec3> =
        snapshot.rigid.state.bodies.iter().map(|body| body.position.into()).collect();
    b.extend(
        snapshot.soft.iter().flat_map(|soft| &soft.nodes).map(|node| Vec3::from(node.position)),
    );
    b.extend(
        snapshot.grains.iter().flat_map(|grains| &grains.grains).map(|(_, grain)| grain.position),
    );
    b.extend(snapshot.material.iter().flat_map(|m| &m.points).map(|point| point.position));
    // A point off the center of every body shows how it turned.
    a.extend(cpu.bodies.iter().map(|id| {
        let body = world.body(*id).unwrap();
        body.position + body.rotation * Vec3::splat(0.3)
    }));
    b.extend(snapshot.rigid.state.bodies.iter().map(|body| {
        Vec3::from(body.position) + Quat::from_array(body.orientation) * Vec3::splat(0.3)
    }));
    assert_eq!(a.len(), b.len());
    [a, b]
}

/// Compare after `steps`, with enough iterations for both orders of solving to
/// converge. Things must have moved much more than they differ.
fn check(name: &str, mut scene: Scene, steps: u32, limit: f32) {
    scene.world.iterations = scene.world.iterations.max(40);
    scene.coupling_iterations = scene.coupling_iterations.max(24);
    let [start, same] = both(&scene, 0);
    assert_eq!(start, same, "{name}");
    let [a, b] = both(&scene, steps);
    let farthest =
        |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(a, b)| a.distance(*b)).fold(0.0, f32::max);
    let (difference, moved) = (farthest(&a, &b), farthest(&a, &start));
    println!("{name}: {difference}, moved {moved}");
    assert!(difference < limit && moved > 15.0 * limit, "{name}: {difference}, {moved}");
}

#[test]
fn recipes_match_the_cpu_world() {
    for (name, steps, limit) in [
        // Stacked boxes settle a margin of 1 cm into each other on the CPU,
        // and just touch on the GPU.
        ("rigid-collision-board", 28, 0.04),
        ("elastic-mechanism-board", 40, 4.0e-3),
        ("elastic-contact-tray", 60, 1.0e-3),
        ("granular-platform", 200, 1.0e-4),
        ("material-spring-plate", 200, 1.0e-4),
        ("material-mechanism-press", 200, 1.5e-3),
        ("toy-spring-platform", 60, 1.0e-3),
    ] {
        check(name, recipe(name), steps, limit);
    }
}

/// Nodes that hang on a body lost their fall to rounding once.
#[test]
fn tiny_steps_keep_all_of_gravity() {
    let scene = recipe("mixed-granular-tray");
    let [_, gpu] = both(&scene, 1000);
    // The bars and the net between them fall freely.
    let fall = 0.5 * 4.0 * 0.125 * 0.125 * (-0.4f32 * 0.125 / 3.0).exp();
    for (index, height) in [(1, 1.8), (2, 1.8), (11, 1.5)] {
        assert!((height - gpu[index].z - fall).abs() < 3.0e-4, "{} {fall}", gpu[index].z);
    }
}

#[test]
fn timed_impulses_move_toys_like_on_the_cpu() {
    for (name, body, speed) in [
        ("toy-elastic-lattice", 31, v(2.0, 0.5, 1.0)),
        ("toy-chain-curtain", 13, v(0.0, 3.0, 0.0)),
        ("toy-folding-shapes", 11, v(1.0, 0.5, 1.0)),
        ("toy-suspension-bridge", 10, v(0.0, 0.5, 1.0)),
        ("toy-pendulum-sculpture", 17, v(0.0, 1.5, 0.0)),
        ("toy-gear-board", 6, v(0.0, 2.0, 0.0)),
    ] {
        let mut scene = recipe(name);
        let desc = &scene.bodies[body].1;
        assert_eq!(desc.motion, Motion::Dynamic, "{name}");
        let mass = desc.size.x * desc.size.y * desc.size.z * desc.density;
        let at = desc.position + v(0.4 * desc.size.x, 0.0, 0.0);
        let point = if name == "toy-gear-board" { at } else { desc.position };
        scene.impulses.push(SceneImpulse {
            body: body as u32,
            step: 5,
            impulse: speed * mass,
            point,
            space: PointSpace::World,
        });
        // The impulse comes at the start of the sixth step.
        let quiet = both(&scene, 5);
        let mut calm = scene.clone();
        calm.impulses.clear();
        assert_eq!(both(&calm, 5), quiet, "{name}");
        check(name, scene, 35, 1.0e-4);
    }
}

#[test]
fn every_kind_of_entry_runs_on_the_gpu() {
    let scene = scene("tests/reference/everything.fscene");
    let mut gpu = SceneWorld::new(context(), &scene).unwrap();
    // The kinematic body has its velocities changed on time, however the steps
    // are cut.
    for steps in [1, 2, 3, 50, 0, 44] {
        gpu.advance(steps).unwrap();
    }
    let snapshot = gpu.world.snapshot().unwrap();
    let mut cpu = scene.instantiate().unwrap();
    for _ in 0..100 {
        cpu.world.step().unwrap();
    }
    assert_eq!((snapshot.status, snapshot.completed_steps), (WorldStatus::Ready, 100));
    for (index, id) in cpu.bodies.iter().enumerate() {
        let a = cpu.world.body(*id).unwrap();
        let b = &snapshot.rigid.state.bodies[index];
        let apart = a.position.distance(b.position.into());
        let turned = 1.0 - a.rotation.dot(Quat::from_array(b.orientation)).abs();
        assert!(apart < 1.0e-3 && turned < 1.0e-3, "{index}: {apart} {turned}");
    }
}

#[test]
fn scenes_beyond_the_gpu_world_are_refused() {
    let mut scene = recipe("material-spring-plate");
    scene.materials.push(scene.materials[0].clone());
    assert!(SceneWorld::new(context(), &scene).is_err());
    let mut scene = recipe("toy-gear-board");
    scene.bodies[0].1.density = -1.0;
    assert!(SceneWorld::new(context(), &scene).is_err());
}

const DT: f32 = 1.0 / 120.0;

/// Without gravity: a ball that turns `spin` rad/s, a ball at rest and a body
/// that moves 1 m/s along X.
fn spinning(spin: f32) -> Scene {
    let ball = |y| BodyDesc {
        shape: Shape::Sphere,
        size: Vec3::splat(0.4),
        position: v(0.0, y, 0.0),
        ..BodyDesc::default()
    };
    let mut scene = Scene::default();
    scene.world.gravity = 0.0;
    scene.world.damping = 0.0;
    scene.world.timestep = 1.0 / 120.0;
    let turning = BodyDesc { angular_velocity: Vec3::Z * spin, ..ball(0.0) };
    let moving = BodyDesc { motion: Motion::Kinematic, velocity: Vec3::X, ..ball(6.0) };
    scene.bodies = [turning, ball(3.0), moving].map(|desc| (String::new(), desc)).to_vec();
    scene
}

fn push(body: u32, step: u64, impulse: Vec3, point: Vec3) -> SceneImpulse {
    SceneImpulse { body, step, impulse, point, space: PointSpace::Local }
}

fn drive(step: u64, x: f32) -> SceneVelocity {
    SceneVelocity { body: 2, step, velocity: Vec3::X * x, angular_velocity: Vec3::ZERO }
}

fn places(world: &mut SceneWorld) -> Vec<Vec3> {
    let state = world.world.snapshot().unwrap().rigid.state;
    state.bodies.iter().map(|body| body.position.into()).collect()
}

/// Where the CPU gets in this many steps, with as many halvings as it needs.
fn on_the_cpu(scene: &Scene, steps: u32) -> Vec<Vec3> {
    let mut scene = scene.clone();
    scene.world.max_step_halvings = 6;
    let mut cpu = scene.instantiate().unwrap();
    (0..steps).for_each(|_| cpu.world.step().unwrap());
    cpu.bodies.iter().map(|id| cpu.world.body(*id).unwrap().position).collect()
}

fn assert_near(a: &[Vec3], b: &[Vec3]) {
    let near = a.iter().zip(b).all(|(a, b)| a.distance(*b) < 1.0e-5);
    assert!(near && a.len() == b.len(), "{a:?}\n{b:?}");
}

#[test]
fn a_step_that_stays_rejected_is_an_error_and_does_not_count() {
    // 3.3 rad per step, where half a radian is the limit.
    let mut scene = spinning(400.0);
    let mass = 0.4f32.powi(3) * std::f32::consts::PI / 6.0;
    scene.impulses =
        vec![push(1, 0, Vec3::Y * mass, Vec3::ZERO), push(1, 2, Vec3::X * mass, Vec3::ZERO)];
    scene.velocities = vec![drive(2, -3.0)];

    // The CPU world, like the C++ one, reports an error and stays where it is.
    scene.world.max_step_halvings = 0;
    let mut cpu = scene.instantiate().unwrap();
    assert!(cpu.world.step().is_err() && cpu.world.step_count() == 0);

    let mut gpu = SceneWorld::new(context(), &scene).unwrap();
    for levels in [0, 0, 1, 2] {
        let result = gpu.step(levels);
        let text = format!("{:?}", result.as_ref().err());
        assert!(result.is_err() && text.contains("Rejected"), "{text}");
        assert_eq!(gpu.step_count().unwrap(), 0);
        assert_eq!(gpu.world.snapshot().unwrap().status, WorldStatus::Rejected);
    }
    for step in 1..=5 {
        gpu.step(3).unwrap();
        assert_eq!(gpu.step_count().unwrap(), step);
    }
    // Every command came once, at its step.
    assert_near(&places(&mut gpu), &on_the_cpu(&scene, 5));
}

#[test]
fn a_step_that_breaks_off_covers_only_its_rest_later() {
    let mut scene = recipe("granular-contact-tray");
    let mut desc = spinning(0.0).bodies[2].1;
    desc.position = v(0.0, 50.0, 50.0);
    scene.bodies.push((String::new(), desc));
    let clock = scene.bodies.len() - 1;
    let dt = scene.world.timestep as f32;
    let mut gpu = SceneWorld::new(context(), &scene).unwrap();
    gpu.advance(278).unwrap();
    let mut broken_off = 0;
    let time = |gpu: &mut SceneWorld| places(gpu)[clock].x / dt;
    for step in 279..=700 {
        for levels in [1, 2] {
            if gpu.step(levels).is_ok() {
                break;
            }
            let part = time(&mut gpu) - (step - 1) as f32;
            assert!((-0.01..0.99).contains(&part), "{part}");
            broken_off += u32::from(part > 0.1);
            assert_eq!(gpu.step_count().unwrap(), step - 1);
        }
        if gpu.step_count().unwrap() < step {
            gpu.step(6).unwrap();
        }
        assert_eq!(gpu.step_count().unwrap(), step);
        let error = time(&mut gpu) - step as f32;
        assert!(error.abs() < 0.01, "step {step}: {error}");
    }
    assert!(broken_off > 0);
    // Queued steps finish it as well.
    for _ in 0..2000 {
        let step = gpu.step_count().unwrap();
        let start = time(&mut gpu);
        if gpu.step(1).is_err() && time(&mut gpu) > start + 0.1 {
            gpu.resume().unwrap();
            gpu.advance_divided(1, 6).unwrap();
            assert_eq!(gpu.step_count().unwrap(), step + 1);
            let covered = time(&mut gpu) - start;
            assert!((covered - 1.0).abs() < 0.01, "step {step}: {covered}");
            return;
        }
        while gpu.step_count().unwrap() == step {
            gpu.step(6).unwrap();
        }
    }
    panic!("no step broke off");
}

#[test]
fn queued_steps_behind_a_rejection_do_not_count_and_their_commands_wait() {
    let mut scene = spinning(0.0);
    let mass = 0.4f32.powi(3) * std::f32::consts::PI / 6.0;
    // An impulse at the edge turns the first ball by 1.7 rad per step.
    let side = Vec3::Y * mass * 0.4 * 0.2 * 200.0;
    scene.impulses = vec![
        push(0, 2, side, Vec3::X * 0.2),
        push(1, 0, Vec3::Y * mass, Vec3::ZERO),
        push(1, 5, Vec3::X * mass, Vec3::ZERO),
    ];
    scene.velocities = vec![drive(1, 2.0), drive(4, -3.0), drive(6, 0.5)];
    let expected = on_the_cpu(&scene, 12);
    for in_view in [false, true] {
        let mut gpu = SceneWorld::new(context(), &scene).unwrap();
        gpu.advance(3).unwrap();
        gpu.advance_divided(5, 1).unwrap();
        assert_eq!(gpu.step_count().unwrap(), 2);
        assert!((places(&mut gpu)[2].x - 3.0 * DT).abs() < 1.0e-5);
        if in_view {
            let mut viewer = Viewer::new();
            let view = loop {
                if let Some(view) = viewer.poll(&gpu.world).unwrap() {
                    break view;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            };
            gpu.resume_in_view(&view).unwrap();
        } else {
            gpu.resume().unwrap();
        }
        assert_eq!(gpu.step_count().unwrap(), 2);
        gpu.advance_divided(3, 2).unwrap();
        gpu.advance_divided(5, 3).unwrap();
        assert_eq!(gpu.step_count().unwrap(), 10);
        gpu.step(3).unwrap();
        gpu.step(3).unwrap();
        assert_eq!(gpu.step_count().unwrap(), 12);
        assert_near(&places(&mut gpu), &expected);
    }
    // `step` picks up a rejected queue by itself.
    let mut gpu = SceneWorld::new(context(), &scene).unwrap();
    gpu.advance(8).unwrap();
    for step in 3..=12 {
        gpu.step(3).unwrap();
        assert_eq!(gpu.step_count().unwrap(), step);
    }
    assert_near(&places(&mut gpu), &expected);
}
