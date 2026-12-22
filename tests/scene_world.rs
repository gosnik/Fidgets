//! Scenes on the GPU against the same scenes on the CPU.

use std::sync::OnceLock;

use fidgets_physics::{
    cpu::{Motion, PointSpace, Quat, Vec3},
    scene::{Scene, SceneImpulse},
    GpuContext, RobotGpuContext, SceneWorld, WorldStatus,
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
    assert_eq!((snapshot.completed_steps, gpu.step_count()), (steps, u64::from(steps)));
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
