use std::sync::OnceLock;

use fidgets_physics::{
    Body, Collider, ColliderShape, Constraint, Error, GpuContext, Impulse, LiveWorld, PointJoint,
    PositionMotor, RevoluteJoint, RobotGpuContext, RobotScene, RobotWorld, Settings, WorldStatus,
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

fn settings(iterations: u32) -> Settings {
    Settings { dt: 1.0 / 120.0, iterations, gravity: [0.0, 0.0, -10.0] }
}

fn cube(position: [f32; 3]) -> Body {
    Body { principal_inertia: [0.04 * 2.0 / 3.0; 3], ..Body::sphere(position, 0.2, 1.0) }
}

fn cube_shape(body: Option<usize>) -> Collider {
    Collider::new(body, ColliderShape::Box { half_extents: [0.2; 3] })
}

fn floor() -> Collider {
    Collider {
        orientation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2).to_array(),
        ..Collider::new(None, ColliderShape::HalfSpace)
    }
}

/// Columns of three boxes, with extra bodies far away to pick the solver path.
fn columns(count: usize, extra: usize) -> (Vec<Body>, Vec<Collider>) {
    let mut bodies = Vec::new();
    let mut colliders = vec![floor()];
    for index in 0..3 * count {
        colliders.push(cube_shape(Some(index)));
        bodies.push(cube([(index / 3) as f32, 0.0, 0.2 + 0.4 * (index % 3) as f32]));
    }
    for index in 0..extra {
        colliders.push(cube_shape(Some(bodies.len())));
        bodies.push(cube([index as f32, 50.0, 0.2]));
    }
    (bodies, colliders)
}

fn scene<'a>(iterations: u32, bodies: &'a [Body], colliders: &'a [Collider]) -> RobotScene<'a> {
    RobotScene { settings: settings(iterations), bodies, colliders, ..Default::default() }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    Vec3::from(a).distance(b.into())
}

/// Two iterations can't carry a column from a cold start, so this fails if an
/// edit loses the accepted contact forces.
fn check_contacts_survive(extra: usize, limit: f32) {
    let (bodies, colliders) = columns(4, extra);
    let scene = scene(2, &bodies, &colliders);
    let mut plain = RobotWorld::from_scene(context(), &scene).unwrap();
    let mut live = LiveWorld::new(context(), &scene).unwrap();
    plain.advance(120).unwrap();
    live.advance(120).unwrap();
    // The middle column goes. Its neighbors have other indices from now on.
    let survivor = live.body_id(9).unwrap();
    for index in 3..6 {
        live.remove_body(live.body_id(index).unwrap()).unwrap();
    }
    let added = live.insert_body(cube([0.0, 90.0, 5.0])).unwrap();
    assert_eq!(live.body_index(added), None);
    let before = live.snapshot().unwrap();
    assert_eq!(before.state.completed_steps, 120);
    assert_eq!(live.body_index(survivor), Some(7));
    let kept = plain.snapshot().unwrap();
    let load = |contacts: &[fidgets_physics::ContactSample], body: usize| {
        contacts
            .iter()
            .filter(|contact| contact.bodies == [None, Some(body)])
            .map(|contact| contact.normal_force)
            .sum::<f32>()
    };
    assert_eq!(load(&before.contacts, 7), load(&kept.contacts, 9));
    assert_eq!(before.state.bodies[7], kept.state.bodies[9]);

    let a = plain.advance_and_snapshot(1).unwrap();
    let b = live.world().unwrap().advance_and_snapshot(1).unwrap();
    assert_eq!(b.state.completed_steps, 121);
    let (a_load, b_load) = (load(&a.contacts, 9), load(&b.contacts, 7));
    assert!((a_load - b_load).abs() < limit, "{a_load} {b_load}");
    let mut cold = RobotWorld::from_scene(
        context(),
        &RobotScene { bodies: &kept.state.bodies, ..scene },
    )
    .unwrap();
    let c_load = load(&cold.advance_and_snapshot(1).unwrap().contacts, 9);
    assert!((a_load - c_load).abs() > 4.0 * limit, "{a_load} {c_load}");
}

#[test]
fn edits_keep_contact_forces_in_small_worlds() {
    check_contacts_survive(0, 1.0);
}

#[test]
fn edits_keep_contact_forces_in_large_worlds() {
    check_contacts_survive(280, 1.0);
}

#[test]
fn growing_past_the_small_graph_limits_keeps_the_state() {
    let (bodies, colliders) = columns(2, 0);
    let mut live = LiveWorld::new(context(), &scene(10, &bodies, &colliders)).unwrap();
    live.advance(60).unwrap();
    let small = live.snapshot().unwrap();
    assert_eq!(live.world().unwrap().pair_usage().unwrap(), None);
    let mut added = Vec::new();
    for index in 0..300 {
        let body = live.insert_body(cube([(index % 20) as f32, 5.0 + (index / 20) as f32, 0.2])).unwrap();
        live.insert_collider(Some(body), cube_shape(None)).unwrap();
        added.push(body);
    }
    let large = live.snapshot().unwrap();
    assert_eq!(large.state.bodies[..6], small.state.bodies);
    assert_eq!(large.contacts, small.contacts);
    assert!(live.world().unwrap().pair_usage().unwrap().is_some());
    live.advance(30).unwrap();
    for body in added {
        live.remove_body(body).unwrap();
    }
    live.advance(30).unwrap();
    assert_eq!(live.world().unwrap().pair_usage().unwrap(), None);
    let end = live.snapshot().unwrap();
    assert_eq!((end.state.status, end.state.completed_steps), (WorldStatus::Ready, 120));
    for (body, start) in end.state.bodies.iter().zip(&bodies) {
        assert!(distance(body.position, start.position) < 0.01, "{body:?}");
    }
}

#[test]
fn handles_never_reach_a_later_occupant() {
    let mut live = LiveWorld::new(context(), &RobotScene { settings: settings(4), ..Default::default() }).unwrap();
    live.advance(3).unwrap();
    let first = live.insert_body(cube([0.0, 0.0, 1.0])).unwrap();
    let shape = live.insert_collider(Some(first), cube_shape(None)).unwrap();
    live.advance(1).unwrap();
    assert_eq!((live.body_index(first), live.collider_index(shape)), (Some(0), Some(0)));
    live.remove_body(first).unwrap();
    let second = live.insert_body(cube([0.0, 0.0, 3.0])).unwrap();
    assert_ne!(first, second);
    live.advance(1).unwrap();
    assert_eq!((live.body_index(first), live.body_index(second)), (None, Some(0)));
    // The body took its collider along.
    assert_eq!(live.collider_index(shape), None);
    assert!(matches!(live.remove_body(first), Err(Error::InvalidInput(_))));
    assert!(live.set_body(first, cube([0.0; 3])).is_err());
    assert!(live.insert_collider(Some(first), cube_shape(None)).is_err());
    assert!(live.set_collision_filter(shape, 1, 1).is_err());
    assert!(live.insert_body(Body { orientation: [0.0; 4], ..cube([0.0; 3]) }).is_err());
    let end = live.snapshot().unwrap().state;
    assert_eq!((end.bodies.len(), end.completed_steps), (1, 5));
    assert!((end.bodies[0].linear_velocity[2] + 10.0 / 120.0).abs() < 1.0e-4);
}

#[test]
fn joints_and_constraints_come_and_go() {
    let anchored = |index: usize| PointJoint::ball([None, Some(index)], [[index as f32, 0.0, 2.0], [0.0, 0.0, 0.5]]);
    let bodies = [0.0, 1.0].map(|x| cube([x, 0.0, 1.5]));
    let constraints = [0, 1].map(|index| Constraint::Point(anchored(index)));
    let mut live = LiveWorld::new(
        context(),
        &RobotScene { settings: settings(30), bodies: &bodies, constraints: &constraints, ..Default::default() },
    )
    .unwrap();
    live.advance(60).unwrap();
    let ids = [0, 1].map(|index| live.body_id(index).unwrap());
    let ropes = [0, 1].map(|index| live.constraint_id(index).unwrap());
    let before = live.world().unwrap().constraint_states().unwrap();
    live.remove_constraint(ropes[0]).unwrap();
    // A motor holds an arm out from the second body.
    let arm = live.insert_body(cube([1.5, 0.0, 1.5])).unwrap();
    let joint = RevoluteJoint {
        bodies: [9, 9],
        anchors: [[0.0; 3], [-0.5, 0.0, 0.0]],
        axes: [[0.0, 0.0, 1.0]; 2],
        references: [[1.0, 0.0, 0.0]; 2],
        limits: [-3.0, 3.0],
        motor: PositionMotor { target: 0.5, stiffness: 5.0, damping: 1.0, max_torque: 10.0 },
    };
    let hinge = live.insert_joint([ids[1], arm], joint).unwrap();
    let after = live.world().unwrap().constraint_states().unwrap();
    assert_eq!(after, before[1..]);
    live.advance(30).unwrap();
    let state = live.snapshot().unwrap();
    // The first body falls freely for 30 steps and the second still hangs.
    let time = 30.0 / 120.0;
    assert!((state.state.bodies[0].linear_velocity[2] + 10.0 * time).abs() < 0.01);
    let pivot = |body: &Body| {
        Vec3::from(body.position) + Quat::from_array(body.orientation) * Vec3::new(0.0, 0.0, 0.5)
    };
    assert!(pivot(&state.state.bodies[1]).distance(Vec3::new(1.0, 0.0, 2.0)) < 0.01);
    assert!(state.joints[0].angle > 0.05, "{:?}", state.joints);
    // A drive set on the world itself survives edits.
    let index = live.joint_index(hinge).unwrap();
    let motor = PositionMotor { target: -0.5, stiffness: 50.0, damping: 5.0, max_torque: 50.0 };
    live.world().unwrap().set_motor(index, motor).unwrap();
    live.remove_body(ids[0]).unwrap();
    live.advance(120).unwrap();
    assert!((live.snapshot().unwrap().joints[0].angle + 0.5).abs() < 0.1);
    live.remove_joint(hinge).unwrap();
    live.advance(60).unwrap();
    let end = live.snapshot().unwrap();
    assert!(end.joints.is_empty());
    assert!(end.state.bodies[1].linear_velocity[2] < -4.0);
    // Removing the body takes its last rope along.
    live.remove_body(ids[1]).unwrap();
    assert_eq!(live.constraint_index(ropes[1]), None);
    assert!(live.world().unwrap().constraint_states().unwrap().is_empty());
}

#[test]
fn collision_filters_change_on_a_live_world() {
    for extra in [0, 280] {
        let (bodies, colliders) = columns(4, extra);
        let mut live = LiveWorld::new(context(), &scene(10, &bodies, &colliders)).unwrap();
        live.advance(30).unwrap();
        let ground = live.collider_id(0).unwrap();
        let shape = |live: &LiveWorld, body: usize| live.collider_id(body + 1).unwrap();
        // The top box of column 0 ignores everything, that of column 1 only its
        // support, and that of column 2 shares a negative group with it.
        live.set_collision_filter(shape(&live, 2), 1, 0).unwrap();
        let [a, b] = [5, 4].map(|index| live.body_id(index).unwrap());
        live.set_pair_collision(a, b, false).unwrap();
        for index in [7, 8] {
            live.set_collision_group(shape(&live, index), -2).unwrap();
        }
        live.advance(20).unwrap();
        let heights = |live: &mut LiveWorld| {
            live.snapshot().unwrap().state.bodies.iter().map(|body| body.position[2]).collect::<Vec<_>>()
        };
        let during = heights(&mut live);
        let fallen = 0.5 * 10.0 * (20.0_f32 / 120.0).powi(2);
        for index in [2, 5, 8] {
            assert!((1.0 - during[index] - fallen).abs() < 0.02, "{extra} {index}: {during:?}");
        }
        assert!((during[11] - 1.0).abs() < 0.01);
        // Ground that refuses everyone lets go of the last column as well.
        live.set_collision_filter(ground, 0, 0).unwrap();
        live.advance(20).unwrap();
        assert!((0.2 - heights(&mut live)[9] - fallen).abs() < 0.03, "{extra}");
    }
}

#[test]
fn commands_frictions_and_fractures_follow_their_bodies() {
    let bodies = [0.0, 2.0, 4.0, 4.4].map(|x| cube([x, 0.0, 0.2]));
    let mut colliders = vec![floor()];
    colliders.extend((0..4).map(|index| cube_shape(Some(index))));
    let weld = PointJoint {
        fracture: 1.0e-3,
        ..PointJoint::weld([Some(2), Some(3)], [[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]], &bodies, 0.5).unwrap()
    };
    let constraints = [Constraint::Point(weld)];
    let scene = RobotScene { constraints: &constraints, ..scene(10, &bodies, &colliders) };
    let mut live = LiveWorld::new(context(), &scene).unwrap();
    let world = live.world().unwrap();
    world.set_collider_friction(2, 0.0).unwrap();
    world.set_collider_friction(0, 0.0).unwrap();
    world.schedule_impulse(20, 1, Impulse { linear: [0.0, 1.0, 0.0], ..Default::default() }).unwrap();
    world.schedule_impulse(20, 0, Impulse { linear: [0.0, 5.0, 0.0], ..Default::default() }).unwrap();
    world.apply_impulse(3, Impulse { angular: [0.0, 0.0, 0.3], ..Default::default() }).unwrap();
    live.advance(10).unwrap();
    assert!(live.world().unwrap().constraint_states().unwrap()[0].broken);
    live.remove_body(live.body_id(0).unwrap()).unwrap();
    assert!(live.world().unwrap().constraint_states().unwrap()[0].broken);
    live.advance(30).unwrap();
    let end = live.snapshot().unwrap().state;
    assert_eq!(end.completed_steps, 40);
    // Without friction the push of one N·s keeps one kilogram at 1 m/s.
    assert!((end.bodies[0].linear_velocity[1] - 1.0).abs() < 1.0e-3, "{:?}", end.bodies[0]);
    assert!((end.bodies[0].position[1] - 20.0 / 120.0).abs() < 1.0e-3);
    assert!(live.world().unwrap().constraint_states().unwrap()[0].broken);
}

#[test]
fn a_world_that_ran_out_of_pairs_resumes_with_more() {
    let (bodies, colliders) = columns(100, 0);
    let mut live = LiveWorld::new(
        context(),
        &RobotScene { pair_capacity: 50, ..scene(10, &bodies, &colliders) },
    )
    .unwrap();
    live.advance(10).unwrap();
    assert_eq!(live.snapshot().unwrap().state.status, WorldStatus::Rejected);
    let usage = live.world().unwrap().pair_usage().unwrap().unwrap();
    assert!(usage.peak >= 300, "{usage:?}");
    live.set_pair_capacity(4 * usage.peak);
    assert_eq!(live.snapshot().unwrap().state.status, WorldStatus::Rejected);
    live.resume();
    live.advance(10).unwrap();
    let end = live.snapshot().unwrap().state;
    assert_eq!((end.status, end.completed_steps), (WorldStatus::Ready, 10));
    assert_eq!(live.world().unwrap().submitted_steps(), 10);
}

#[test]
fn a_placed_body_starts_afresh() {
    let (bodies, colliders) = columns(1, 0);
    let mut live = LiveWorld::new(context(), &scene(10, &bodies, &colliders)).unwrap();
    live.advance(30).unwrap();
    let top = live.body_id(2).unwrap();
    live.set_body(top, cube([3.0, 0.0, 4.0])).unwrap();
    let placed = live.snapshot().unwrap();
    assert_eq!(placed.state.bodies[2], cube([3.0, 0.0, 4.0]));
    assert!(placed.contacts.iter().all(|contact| !contact.bodies.contains(&Some(2))));
    // Another edit keeps the motion since.
    live.advance(12).unwrap();
    live.insert_body(cube([9.0, 9.0, 9.0])).unwrap();
    let speed = live.snapshot().unwrap().state.bodies[2].linear_velocity[2];
    assert!((speed + 1.0).abs() < 1.0e-3, "{speed}");
}
