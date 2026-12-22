//! Behavior of the CPU world that needs no reference: conservation, sleep,
//! handles, filters and groups.

use fidgets_physics::cpu::{
    BodyDesc, BodyId, CollisionFilter, CpuPolicy, GrainDesc, GrainMaterial, ImpulseCommand,
    JointDesc, Motion, PhysicsWorld, PointSpace, Shape, SoftBodyDesc, SoftNodeDesc, Vec3,
    WorldConfig,
};

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

fn world(gravity: f32) -> PhysicsWorld {
    PhysicsWorld::new(WorldConfig { gravity, ..WorldConfig::default() }).unwrap()
}

fn floor(world: &mut PhysicsWorld) -> BodyId {
    let desc = BodyDesc {
        motion: Motion::Fixed,
        size: v(8.0, 8.0, 1.0),
        position: v(0.0, 0.0, -0.5),
        ..BodyDesc::default()
    };
    world.create_body(&desc).unwrap()
}

fn cube(position: Vec3) -> BodyDesc {
    BodyDesc { size: Vec3::splat(0.4), position, density: 100.0, ..BodyDesc::default() }
}

#[test]
fn grains_and_bodies_exchange_momentum_exactly() {
    let mut w = PhysicsWorld::new(WorldConfig {
        timestep: 1.0 / 1920.0,
        gravity: 0.0,
        damping: 0.0,
        ..WorldConfig::default()
    })
    .unwrap();
    let ball = BodyDesc { shape: Shape::Sphere, velocity: v(-0.5, 0.1, 0.0), ..cube(Vec3::ZERO) };
    let ball = w.create_body(&ball).unwrap();
    let material =
        GrainMaterial { normal_stiffness: 2.0e4, friction: 1.0, ..GrainMaterial::default() };
    for i in 0..5 {
        let position = v(-0.27, 0.13 * (i as f32 - 2.0), 0.03);
        let velocity = v(0.4, 0.0, 0.1);
        w.create_grain(&GrainDesc { position, velocity, material, ..GrainDesc::default() })
            .unwrap();
    }
    let totals = |w: &PhysicsWorld| {
        let body = w.body(ball).unwrap();
        let mut linear = body.velocity * body.mass;
        let mut angular = body.position.cross(linear) + body.angular_velocity * body.inertia.x;
        for grain in w.grains().into_iter().filter_map(|id| w.grain(id)) {
            let momentum = grain.velocity * grain.mass;
            linear += momentum;
            angular += grain.position.cross(momentum) + grain.angular_velocity * grain.inertia;
        }
        (linear, angular)
    };
    let before = totals(&w);
    let mut touched = 0;
    for _ in 0..960 {
        w.step().unwrap();
        touched += w.grain_statistics().contacts;
    }
    let after = totals(&w);
    assert!(touched > 5);
    assert!((after.0 - before.0).length() < 2.0e-4, "{before:?} {after:?}");
    assert!((after.1 - before.1).length() < 2.0e-4, "{before:?} {after:?}");
}

#[test]
fn resting_bodies_sleep_and_a_push_wakes_them() {
    let mut w = world(-10.0);
    w.set_policy(CpuPolicy { sleeping: true, profiling: true, ..w.policy().clone() }).unwrap();
    floor(&mut w);
    let bodies = [0.2, 0.6].map(|z| w.create_body(&cube(v(0.0, 0.0, z))).unwrap());
    for _ in 0..240 {
        w.step().unwrap();
    }
    assert_eq!(w.profile().awake_bodies, 0);
    let asleep = bodies.map(|body| w.body(body).unwrap());
    w.step().unwrap();
    assert_eq!(bodies.map(|body| w.body(body).unwrap()), asleep);
    let step = w.step_count();
    let impulse = v(20.0, 0.0, 0.0);
    let [_, body] = bodies;
    let point = Vec3::ZERO;
    w.enqueue_impulse(ImpulseCommand { body, impulse, point, step, space: PointSpace::Local })
        .unwrap();
    for _ in 0..5 {
        w.step().unwrap();
    }
    assert!(w.profile().awake_bodies > 0);
    assert!(w.body(body).unwrap().position.x > asleep[1].position.x + 0.02);
}

#[test]
fn adaptive_iterations_save_work_and_still_hold_a_stack() {
    let run = |adaptive_iterations| {
        let mut w = world(-10.0);
        let policy = CpuPolicy { adaptive_iterations, profiling: true, ..w.policy().clone() };
        w.set_policy(policy).unwrap();
        floor(&mut w);
        let top = [0.2, 0.6, 1.0].map(|z| w.create_body(&cube(v(0.0, 0.0, z))).unwrap())[2];
        let mut iterations = 0;
        for _ in 0..180 {
            w.step().unwrap();
            iterations += w.profile().iterations;
        }
        (iterations, w.body(top).unwrap().position.z)
    };
    let [fixed, adaptive] = [run(false), run(true)];
    assert!(adaptive.0 < fixed.0, "{adaptive:?} {fixed:?}");
    // The penalty solver lets the stack sink a little.
    assert!((adaptive.1 - fixed.1).abs() < 1.0e-3 && fixed.1 > 0.95);
}

#[test]
fn filters_and_removal_take_effect_between_steps() {
    let mut w = world(-10.0);
    let base = floor(&mut w);
    let [a, b] = [0.0, 2.0].map(|x| w.create_body(&cube(v(x, 0.0, 0.2))).unwrap());
    for _ in 0..60 {
        w.step().unwrap();
    }
    w.set_body_filter(a, CollisionFilter { mask: 0, ..CollisionFilter::default() }).unwrap();
    for _ in 0..60 {
        w.step().unwrap();
    }
    assert!(w.body(a).unwrap().position.z < -0.5);
    assert!((w.body(b).unwrap().position.z - 0.2).abs() < 0.02);
    assert!(w.remove_body(base) && !w.remove_body(base));
    assert!(w.body(base).is_none());
    // A handle never refers to the next body in its slot.
    let next = w.create_body(&cube(v(5.0, 0.0, 5.0))).unwrap();
    assert!(next != base && w.body(base).is_none());
    for _ in 0..60 {
        w.step().unwrap();
    }
    assert!(w.body(b).unwrap().position.z < -0.5);
    // Handles of another world mean nothing here.
    let mut other = world(0.0);
    let foreign = floor(&mut other);
    assert!(w.body(foreign).is_none() && !w.remove_body(foreign));
}

#[test]
fn removing_a_body_drops_its_joints() {
    let mut w = world(0.0);
    let [a, b] = [0.0, 0.5].map(|x| w.create_body(&cube(v(x, 0.0, 0.0))).unwrap());
    let joint = w.create_joint(&JointDesc::new(Some(a), b, v(0.25, 0.0, 0.0), v(-0.25, 0.0, 0.0)));
    let joint = joint.unwrap();
    w.step().unwrap();
    assert!(w.contains_constraint(joint));
    w.remove_body(a);
    assert!(!w.contains_constraint(joint));
    w.step().unwrap();
}

#[test]
fn groups_join_what_interacts_and_nothing_else() {
    let mut w = world(-10.0);
    let base = floor(&mut w);
    let [a, b, c] = [0.0, 0.5, 3.0].map(|x| w.create_body(&cube(v(x, 0.0, 0.2))).unwrap());
    let ends = (v(0.25, 0.0, 0.0), v(-0.25, 0.0, 0.0));
    w.create_joint(&JointDesc::new(Some(a), b, ends.0, ends.1)).unwrap();
    let mut mesh = SoftBodyDesc::default();
    for x in [-3.0, -2.9] {
        mesh.nodes.push(SoftNodeDesc::new(v(x, 0.0, 3.0), 1.0));
    }
    mesh.edges.push([0, 1]);
    let mesh = w.create_mesh(mesh).unwrap();
    w.step().unwrap();
    let groups = w.interaction_groups();
    let of = |body| groups.iter().find(|group| group.bodies.contains(&body)).unwrap();
    assert_eq!(of(a).bodies, [a, b]);
    assert_eq!(of(c).bodies, [c]);
    assert_eq!(
        (&of(a).boundary_bodies[..], &of(c).boundary_bodies[..]),
        (&[base][..], &[base][..])
    );
    let soft = groups.iter().find(|group| group.meshes == [mesh]).unwrap();
    assert!(soft.bodies.is_empty() && soft.boundary_bodies.is_empty());
}

#[test]
fn clear_leaves_an_empty_world_that_can_be_filled_again() {
    let mut w = world(-10.0);
    let old = floor(&mut w);
    w.create_grain(&GrainDesc { position: v(0.0, 0.0, 1.0), ..GrainDesc::default() }).unwrap();
    w.step().unwrap();
    w.clear();
    assert!(w.bodies().is_empty() && w.grains().is_empty() && w.body(old).is_none());
    floor(&mut w);
    let body = w.create_body(&cube(v(0.0, 0.0, 0.2))).unwrap();
    for _ in 0..60 {
        w.step().unwrap();
    }
    assert!((w.body(body).unwrap().position.z - 0.2).abs() < 0.02);
}

#[test]
fn friction_poses_and_iterations_change_a_running_world() {
    use fidgets_physics::cpu::{BodyDesc, Motion, PhysicsWorld, Quat, Vec3, WorldConfig};
    let slide = |change: Option<f32>| {
        let config = WorldConfig { damping: 0.0, ..WorldConfig::default() };
        let mut world = PhysicsWorld::new(config).unwrap();
        let floor = world
            .create_body(&BodyDesc {
                motion: Motion::Fixed,
                size: Vec3::new(20.0, 4.0, 0.4),
                position: Vec3::new(0.0, 0.0, -0.2),
                friction: 0.6,
                ..BodyDesc::default()
            })
            .unwrap();
        let block = world
            .create_body(&BodyDesc {
                size: Vec3::new(0.6, 0.6, 0.3),
                position: Vec3::new(-6.0, 0.0, 0.15),
                velocity: Vec3::new(2.0, 0.0, 0.0),
                friction: 0.6,
                ..BodyDesc::default()
            })
            .unwrap();
        for id in [floor, block] {
            if let Some(friction) = change {
                world.set_body_friction(id, friction).unwrap();
            }
        }
        for _ in 0..120 {
            world.step().unwrap();
        }
        (world.body(block).unwrap().position.x + 6.0, world, floor, block)
    };
    // It stops, or loses nothing.
    let (rough, ..) = slide(None);
    let (smooth, mut world, floor, block) = slide(Some(0.0));
    assert!((0.01..0.9).contains(&rough), "{rough}");
    assert!((smooth - 2.0).abs() < 0.01, "{smooth}");
    assert!(world.set_body_friction(block, -1.0).is_err());
    assert!(world.set_body_friction(block, f32::NAN).is_err());

    // On a tilted floor without friction it slides down at g sin(a).
    let tilt = Quat::from_rotation_y(0.2);
    let block_position = world.body(block).unwrap().position;
    let still = [Vec3::ZERO; 3];
    let below = [block_position - tilt * Vec3::Z * 0.35, Vec3::ZERO, Vec3::ZERO];
    world.set_body_state(floor, below, tilt).unwrap();
    assert!(world.set_body_state(floor, [Vec3::ZERO, Vec3::X, Vec3::ZERO], tilt).is_err());
    assert!(world.set_body_state(floor, [Vec3::NAN; 3], tilt).is_err());
    assert!(world.set_body_state(block, still, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)).is_err());
    for _ in 0..60 {
        world.step().unwrap();
    }
    let before = world.body(block).unwrap().velocity.x;
    for _ in 0..60 {
        world.step().unwrap();
    }
    let gained = world.body(block).unwrap().velocity.x - before;
    assert!((gained - 0.5 * 4.0 * 0.2_f32.sin() * 0.2_f32.cos()).abs() < 0.02, "{gained}");

    world.set_iterations(3).unwrap();
    assert_eq!(world.config().iterations, 3);
    assert!(world.set_iterations(0).is_err());
    world.step().unwrap();
    let moving = [Vec3::new(0.0, 0.0, 9.0), Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 4.0)];
    world.set_body_state(block, moving, Quat::IDENTITY).unwrap();
    world.step().unwrap();
    // Free flight, with one step of gravity.
    let state = world.body(block).unwrap();
    let dt = 1.0 / 120.0;
    let expected = Vec3::new(dt, 2.0 * dt, 9.0 + (3.0 - 4.0 * dt) * dt);
    assert!((state.position - expected).length() < 1e-4, "{state:?}");
    assert!((state.angular_velocity.z - 4.0).abs() < 1e-3, "{state:?}");
}
