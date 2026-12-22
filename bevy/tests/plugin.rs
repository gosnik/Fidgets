//! The plugin without a window.

use bevy::{prelude::*, time::TimeUpdateStrategy};
use bevy_fidgets::{fidgets, prelude::*, *};
use std::time::Duration;

const STEP: Duration = Duration::from_micros(15_625);

/// An app whose frames take `frame`, with fixed steps of 1/64 s.
fn app_with(settings: Settings, frame: Duration) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        bevy::asset::AssetPlugin::default(),
        PhysicsPlugin::new(settings),
    ));
    app.init_asset::<Mesh>();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(frame));
    app.finish();
    app.cleanup();
    // The first frame has no length.
    app.update();
    app
}

fn app() -> App {
    app_with(Settings { sleep: None, ..default() }, STEP)
}

fn floating() -> App {
    app_with(Settings { sleep: None, gravity: Vec3::ZERO, ..default() }, STEP)
}

fn run(app: &mut App, steps: usize) {
    (0..steps).for_each(|_| app.update());
}

fn spawn(app: &mut App, bundle: impl Bundle) -> Entity {
    app.world_mut().spawn(bundle).id()
}

fn place(app: &App, entity: Entity) -> Vec3 {
    app.world().get::<GlobalTransform>(entity).unwrap().translation()
}

fn velocity(app: &App, entity: Entity) -> Velocity {
    *app.world().get::<Velocity>(entity).unwrap()
}

fn physics(app: &App) -> &Physics {
    app.world().resource::<Physics>()
}

fn physics_mut(app: &mut App) -> Mut<'_, Physics> {
    app.world_mut().resource_mut::<Physics>()
}

fn near(found: Vec3, wanted: Vec3, within: f32) {
    assert!(found.distance(wanted) < within, "found {found}, wanted {wanted}");
}

fn ground(app: &mut App) -> Entity {
    spawn(app, Collider::half_space())
}

#[test]
fn it_does_what_the_bare_world_does() {
    let mut app = app();
    // In the same order, which matters to a pile that falls over.
    spawn(&mut app, (RigidBody::Fixed, Collider::half_space()));
    let mut world = fidgets::World::new(Settings { sleep: None, ..Settings::default() }).unwrap();
    let floor = world.add_body(fidgets::Body::fixed()).unwrap();
    world.add_collider(floor, fidgets::Collider::new(Collider::half_space().shape)).unwrap();
    let mut pairs = Vec::new();
    for k in 0..40 {
        let start = Vec3::new(0.1 * (k % 3) as f32, 0.5 + 0.7 * k as f32, 0.05 * (k % 5) as f32);
        let spin = Vec3::new(k as f32 * 0.1, 1.0, 0.0);
        let entity = spawn(
            &mut app,
            (
                RigidBody::Dynamic,
                Collider::cuboid(0.6, 0.6, 0.6),
                Velocity::angular(spin),
                Transform::from_translation(start),
            ),
        );
        let body = world.add_body(fidgets::Body::dynamic().position(start).spin(spin)).unwrap();
        let shape = Shape::cuboid(Vec3::splat(0.3)).unwrap();
        world.add_collider(body, fidgets::Collider::new(shape)).unwrap();
        pairs.push((entity, body));
    }
    for _ in 0..128 {
        app.update();
        world.step(STEP.as_secs_f32()).unwrap();
    }
    for (entity, body) in pairs {
        let (found, wanted) = (physics(&app).body(entity).unwrap(), world.body(body).unwrap());
        assert_eq!((found.pose(), found.spin()), (wanted.pose(), wanted.spin()));
        let shown = app.world().get::<Transform>(entity).unwrap();
        let velocity = velocity(&app, entity);
        assert_eq!((velocity.linear, velocity.angular), (wanted.velocity(), wanted.spin()));
        // With frames as long as steps, one step late.
        let last = app.world().get::<Motion>(entity).unwrap();
        near(shown.translation, last.last_pose().translation, 1.0e-5);
    }
}

#[test]
fn frames_show_poses_between_the_steps() {
    // 144 frames in a second and 64 steps.
    let frame = Duration::from_secs_f64(1.0 / 144.0);
    let mut app = app_with(Settings { gravity: Vec3::ZERO, ..default() }, frame);
    let speed = Vec3::new(3.0, 0.0, 0.0);
    let spin = Velocity { linear: speed, angular: Vec3::Y };
    let smooth = spawn(&mut app, (RigidBody::Dynamic, Collider::ball(0.1), spin));
    let above = Transform::from_xyz(0.0, 5.0, 0.0);
    let sharp =
        spawn(&mut app, (RigidBody::Dynamic, Collider::ball(0.1), spin, above, NoInterpolation));
    run(&mut app, 10);
    let mut old = [smooth, sharp].map(|entity| place(&app, entity));
    let (mut stood, mut turned) = (0, 0.0);
    for _ in 0..144 {
        app.update();
        let new = [smooth, sharp].map(|entity| place(&app, entity));
        let shift = new[0].x - old[0].x;
        assert!((shift - 3.0 / 144.0).abs() < 1.0e-3, "a frame moved it by {shift} m");
        stood += usize::from(new[1].x == old[1].x);
        let turn = app.world().get::<Transform>(smooth).unwrap().rotation.to_scaled_axis().y;
        assert!((turn - turned - 1.0 / 144.0).abs() < 1.0e-3 || turned == 0.0, "{turned} {turn}");
        (old, turned) = (new, turn);
    }
    assert!((70..90).contains(&stood), "the sharp one stood still in {stood} frames");
}

#[test]
fn colliders_belong_to_the_body_above_them() {
    let mut app = floating();
    // Two boxes on a scaled frame, the second on a joint of the model.
    let body = spawn(
        &mut app,
        (
            RigidBody::Dynamic,
            Velocity::default(),
            Transform::from_xyz(1.0, 0.0, 0.0).with_scale(Vec3::splat(2.0)),
        ),
    );
    let arm = spawn(&mut app, (Transform::from_xyz(0.0, 1.0, 0.0), ChildOf(body)));
    let hand = spawn(
        &mut app,
        (Collider::cuboid(1.0, 1.0, 1.0), Transform::from_xyz(1.0, 0.0, 0.0), ChildOf(arm)),
    );
    let foot = spawn(&mut app, (Collider::cuboid(1.0, 1.0, 1.0), ChildOf(body)));
    run(&mut app, 2);
    let state = physics(&app).body(body).unwrap();
    // Two boxes of 2 m, at (1, 0, 0) and (3, 2, 0).
    assert!((state.mass() - 16_000.0).abs() < 1.0);
    near(state.center_of_mass(), Vec3::new(2.0, 1.0, 0.0), 1.0e-4);
    let ray = |app: &App| {
        let up = Vec3::new(3.0, -5.0, 0.0);
        physics(app).cast_ray(up, Vec3::Y, 20.0, &Seen::default()).unwrap()
    };
    let hit = ray(&app).unwrap();
    assert_eq!((hit.collider, hit.body), (hand, body));
    near(hit.point, Vec3::new(3.0, 1.0, 0.0), 1.0e-4);
    // Move the arm, and the hand moves along with it on its body.
    app.world_mut().get_mut::<Transform>(hand).unwrap().translation.y = 1.0;
    run(&mut app, 1);
    near(ray(&app).unwrap().point, Vec3::new(3.0, 3.0, 0.0), 1.0e-4);
    // Without its hand it only weighs half.
    app.world_mut().entity_mut(hand).despawn();
    run(&mut app, 1);
    assert!((physics(&app).body(body).unwrap().mass() - 8000.0).abs() < 1.0);
    assert!(ray(&app).is_none());
    // Without the body the foot stands alone.
    app.world_mut().entity_mut(body).remove::<RigidBody>();
    run(&mut app, 1);
    assert!(physics(&app).body(body).is_none());
    let hit = physics(&app)
        .cast_ray(Vec3::new(1.0, 9.0, 0.0), Vec3::NEG_Y, 20.0, &Seen::default())
        .unwrap()
        .unwrap();
    assert_eq!((hit.collider, hit.body), (foot, foot));
    app.world_mut().entity_mut(body).despawn();
    run(&mut app, 1);
    let world = physics(&app).world();
    assert_eq!((world.bodies().count(), world.colliders().count()), (0, 0));
}

#[test]
fn children_that_are_bodies_stay_in_the_world() {
    let mut app = app();
    let room = spawn(
        &mut app,
        Transform::from_xyz(10.0, 0.0, 0.0).with_rotation(Quat::from_rotation_y(1.0)),
    );
    let floor = (Collider::cuboid(4.0, 1.0, 4.0), Transform::from_xyz(0.0, -0.5, 0.0));
    spawn(&mut app, (floor, ChildOf(room)));
    let ball = (RigidBody::Dynamic, Collider::ball(0.5), Transform::from_xyz(1.0, 1.0, 0.0));
    let ball = spawn(&mut app, (ball, ChildOf(room)));
    run(&mut app, 128);
    let wanted = Vec3::new(10.0, 0.5, 0.0) + Quat::from_rotation_y(1.0) * Vec3::X;
    near(place(&app, ball), wanted, 0.01);
    near(app.world().get::<Transform>(ball).unwrap().translation, Vec3::new(1.0, 0.5, 0.0), 0.01);
    assert!(app.world().get::<Motion>(ball).unwrap().pose().is_finite());
}

#[test]
fn a_new_transform_is_a_jump() {
    let mut app = floating();
    let still = (RigidBody::Dynamic, Collider::ball(0.5), Velocity::linear(Vec3::X));
    let ball = spawn(&mut app, still);
    run(&mut app, 32);
    app.world_mut().get_mut::<Transform>(ball).unwrap().translation = Vec3::new(0.0, 9.0, 0.0);
    app.update();
    // It isn't shown on the way there, and goes on as fast as before.
    near(place(&app, ball), Vec3::new(0.0, 9.0, 0.0), 0.02);
    run(&mut app, 64);
    near(place(&app, ball), Vec3::new(1.0, 9.0, 0.0), 0.03);
    assert_eq!(velocity(&app, ball).linear, Vec3::X);
    // A new velocity.
    app.world_mut().get_mut::<Velocity>(ball).unwrap().linear = Vec3::NEG_Y;
    run(&mut app, 65);
    near(place(&app, ball), Vec3::new(1.0, 8.0, 0.0), 0.05);
}

#[test]
fn kinematic_bodies_push_where_you_move_them() {
    let mut app = floating();
    let wall = (RigidBody::Kinematic, Collider::cuboid(0.2, 2.0, 2.0), Velocity::default());
    let wall = spawn(&mut app, wall);
    let ball = (RigidBody::Dynamic, Collider::ball(0.5), Velocity::default());
    let ball = spawn(&mut app, (ball, Transform::from_xyz(1.0, 0.0, 0.0)));
    app.add_systems(FixedUpdate, move |mut places: Query<&mut Transform>, time: Res<Time>| {
        let mut place = places.get_mut(wall).unwrap();
        place.translation.x = (place.translation.x + 2.0 * time.delta_secs()).min(1.5);
    });
    run(&mut app, 40);
    // On its way it has the speed that you gave it.
    near(velocity(&app, wall).linear, Vec3::new(2.0, 0.0, 0.0), 0.01);
    assert!(velocity(&app, ball).linear.x > 1.9, "{:?}", velocity(&app, ball));
    run(&mut app, 40);
    near(place(&app, wall), Vec3::new(1.5, 0.0, 0.0), 1.0e-3);
    near(velocity(&app, wall).linear, Vec3::ZERO, 1.0e-3);
    let there = place(&app, ball).x;
    assert!(there > 2.1, "the ball is at {there}");
}

#[test]
fn a_kinematic_body_keeps_its_velocity() {
    let mut app = floating();
    let lift = (RigidBody::Kinematic, Collider::cuboid(1.0, 0.1, 1.0));
    let lift = spawn(&mut app, (lift, Velocity::linear(Vec3::Y)));
    run(&mut app, 65);
    near(place(&app, lift), Vec3::Y, 1.0e-3);
    assert_eq!(velocity(&app, lift).linear, Vec3::Y);
}

#[derive(Resource, Default)]
struct Heard {
    began: Vec<ContactBegan>,
    stayed: usize,
    ended: Vec<ContactEnded>,
    entered: Vec<SensorEntered>,
    left: Vec<SensorLeft>,
    broke: Vec<JointBroke>,
}

fn listen(app: &mut App) {
    fn hear(
        mut heard: ResMut<Heard>,
        mut began: MessageReader<ContactBegan>,
        mut stayed: MessageReader<ContactStayed>,
        mut ended: MessageReader<ContactEnded>,
        mut entered: MessageReader<SensorEntered>,
        mut left: MessageReader<SensorLeft>,
        mut broke: MessageReader<JointBroke>,
    ) {
        heard.began.extend(began.read());
        heard.stayed += stayed.read().count();
        heard.ended.extend(ended.read());
        heard.entered.extend(entered.read());
        heard.left.extend(left.read());
        heard.broke.extend(broke.read());
    }
    app.init_resource::<Heard>().add_systems(Update, hear);
}

#[test]
fn messages_name_the_entities() {
    let mut app = app();
    listen(&mut app);
    let floor = ground(&mut app);
    let zone = spawn(
        &mut app,
        (Collider::cuboid(1.0, 1.0, 1.0).sensor(true), Transform::from_xyz(0.0, 3.0, 0.0)),
    );
    let body = spawn(&mut app, (RigidBody::Dynamic, Transform::from_xyz(0.0, 5.0, 0.0)));
    let part = spawn(&mut app, (Collider::ball(0.25).events(true), ChildOf(body)));
    run(&mut app, 100);
    let heard = app.world().resource::<Heard>();
    let through = SensorEntered { sensor: zone, other: part, body };
    assert_eq!(heard.entered, [through]);
    assert_eq!(heard.left, [SensorLeft { sensor: zone, other: part, body }]);
    let [ContactBegan(hit)] = heard.began[..] else { panic!("{:?}", heard.began) };
    let whose: Vec<_> = hit.colliders.into_iter().zip(hit.bodies).collect();
    assert!(whose.contains(&(floor, floor)) && whose.contains(&(part, body)), "{hit:?}");
    assert!(hit.point.y.abs() < 0.03 && hit.impulse > 0.0);
    assert!(heard.stayed > 10 && heard.ended.is_empty());
    // Even if it goes away.
    app.world_mut().entity_mut(body).despawn();
    run(&mut app, 2);
    let heard = app.world().resource::<Heard>();
    assert_eq!(heard.ended.len(), 1);
    let ended = heard.ended[0];
    assert!(ended.colliders.contains(&part) && ended.bodies.contains(&body), "{ended:?}");
}

#[test]
fn joints_hold_turn_and_break() {
    let mut app = floating();
    listen(&mut app);
    let post = spawn(&mut app, (RigidBody::Fixed, Collider::ball(0.1)));
    let bar = (RigidBody::Dynamic, Collider::cuboid(1.0, 0.1, 0.1), Velocity::default());
    let bar = spawn(&mut app, (bar, Transform::from_xyz(0.5, 0.0, 0.0)));
    // Joints turn about their X axis; let that be Z.
    let turn = Quat::from_rotation_arc(Vec3::X, Vec3::Z);
    let frames =
        [Pose::from_parts(Vec3::ZERO, turn), Pose::from_parts(Vec3::new(-0.5, 0.0, 0.0), turn)];
    let motor = |speed| {
        let spring = Spring { stiffness: 0.0, damping: 1.0e4 };
        let motor = Motor { target: None, speed, spring, strength: 1.0e6 };
        JointKind::Hinge { limits: None, motor: Some(motor) }
    };
    let joint = Joint::new(motor(1.0), [post, bar], frames).breaks_above(5000.0, f32::INFINITY);
    let joint = spawn(&mut app, joint);
    run(&mut app, 64);
    assert!((velocity(&app, bar).angular.z.abs() - 1.0).abs() < 0.05, "{:?}", velocity(&app, bar));
    let handle = physics(&app).joint_handle(joint);
    app.world_mut().get_mut::<Joint>(joint).unwrap().kind = motor(-2.0);
    run(&mut app, 64);
    // It is the same joint with another motor.
    assert_eq!(physics(&app).joint_handle(joint), handle);
    assert!((velocity(&app, bar).angular.z.abs() - 2.0).abs() < 0.1);
    let end = place(&app, bar);
    assert!((end.length() - 0.5).abs() < 0.01);
    physics_mut(&mut app).apply_impulse(bar, end.normalize() * 1000.0, end).unwrap();
    run(&mut app, 3);
    let heard = app.world().resource::<Heard>();
    assert_eq!(heard.broke.len(), 1);
    assert_eq!((heard.broke[0].joint, heard.broke[0].bodies), (joint, [post, bar]));
    assert!(heard.broke[0].force > 5000.0);
    assert!(app.world().get_entity(joint).is_err() && physics(&app).joint_handle(joint).is_none());
}

#[test]
fn options_change_while_it_runs() {
    let mut app = app();
    let options = BodyOptions::default().gravity_scale(0.0).mass(2.0);
    let ball =
        spawn(&mut app, (RigidBody::Dynamic, Collider::ball(0.5), Velocity::default(), options));
    run(&mut app, 64);
    assert_eq!(place(&app, ball), Vec3::ZERO);
    assert_eq!(physics(&app).body(ball).unwrap().mass(), 2.0);
    app.world_mut().get_mut::<BodyOptions>(ball).unwrap().gravity_scale = 0.5;
    run(&mut app, 64);
    let speed = velocity(&app, ball).linear.y;
    assert!((speed + 0.5 * 9.81).abs() < 0.01, "{speed}");
    app.world_mut().entity_mut(ball).remove::<BodyOptions>();
    run(&mut app, 64);
    let faster = velocity(&app, ball).linear.y - speed;
    assert!((faster + 9.81).abs() < 0.02, "{faster}");
    // From now on it stands.
    app.world_mut().entity_mut(ball).insert(RigidBody::Fixed);
    run(&mut app, 2);
    let there = place(&app, ball);
    run(&mut app, 10);
    assert_eq!((place(&app, ball), velocity(&app, ball)), (there, Velocity::default()));
}

#[test]
fn a_larger_scale_makes_a_larger_shape() {
    let mut app = floating();
    let ball = spawn(&mut app, (RigidBody::Dynamic, Collider::ball(0.5)));
    run(&mut app, 2);
    let mass = physics(&app).body(ball).unwrap().mass();
    app.world_mut().get_mut::<Transform>(ball).unwrap().scale = Vec3::splat(2.0);
    run(&mut app, 2);
    let ratio = physics(&app).body(ball).unwrap().mass() / mass;
    assert!((ratio - 8.0).abs() < 1.0e-3, "{ratio}");
    assert_eq!(app.world().get::<Transform>(ball).unwrap().scale, Vec3::splat(2.0));

    // Also of colliders further down, whatever else hangs there, and of those
    // that have no body.
    let far = Vec3::new(50.0, 0.0, 0.0);
    let body = spawn(&mut app, (RigidBody::Fixed, Transform::from_translation(far)));
    app.world_mut().spawn((Transform::default(), ChildOf(body)));
    let part = app.world_mut().spawn((Collider::ball(0.5), ChildOf(body))).id();
    let alone = spawn(&mut app, (Collider::ball(0.5), Transform::from_translation(2.0 * far)));
    run(&mut app, 2);
    for (scaled, hit, at) in [(body, part, far), (alone, alone, 2.0 * far)] {
        app.world_mut().get_mut::<Transform>(scaled).unwrap().scale = Vec3::splat(3.0);
        run(&mut app, 2);
        let from = at + 10.0 * Vec3::Y;
        let found = physics(&app).cast_ray(from, -Vec3::Y, 20.0, &Seen::default());
        let found = found.unwrap().unwrap();
        assert_eq!(found.collider, hit);
        assert!((found.distance - 8.5).abs() < 1.0e-3, "{found:?}");
    }
}

#[test]
fn queries_find_entities() {
    let mut app = floating();
    let row: Vec<Entity> = (0..3)
        .map(|k| {
            spawn(&mut app, (Collider::ball(0.5), Transform::from_xyz(2.0 * k as f32, 0.0, 0.0)))
        })
        .collect();
    run(&mut app, 1);
    let physics = physics(&app);
    let from = Vec3::new(-5.0, 0.0, 0.0);
    let hits = physics.cast_ray_all(from, Vec3::X, 20.0, &Seen::default()).unwrap();
    assert_eq!(hits.iter().map(|hit| hit.collider).collect::<Vec<_>>(), row);
    let seen = Seen::without(&row[..1]);
    let hit = physics.cast_ray(from, Vec3::X, 20.0, &seen).unwrap().unwrap();
    assert_eq!(hit.body, row[1]);
    near(hit.point, Vec3::new(1.5, 0.0, 0.0), 1.0e-4);
    let probe = Shape::ball(0.25).unwrap();
    let start = Pose::from_translation(from);
    let hit = physics.cast_shape(&probe, start, Vec3::X, 20.0, &Seen::default()).unwrap().unwrap();
    assert_eq!(hit.collider, row[0]);
    assert!((hit.distance - 4.25).abs() < 1.0e-3);
    let wide = Shape::ball(1.6).unwrap();
    let found = physics.overlap(&wide, Pose::IDENTITY, &Seen::default()).unwrap();
    assert!(found.len() == 2 && row[..2].iter().all(|ball| found.contains(ball)));
    let closest = physics.closest_point(Vec3::new(4.0, 2.0, 0.0), 5.0, &Seen::default());
    let closest = closest.unwrap().unwrap();
    assert_eq!(closest.collider, row[2]);
    assert!((closest.distance - 1.5).abs() < 1.0e-3);
}

#[test]
fn characters_walk_jump_and_stand_in_the_way() {
    let mut app = app();
    listen(&mut app);
    let floor = ground(&mut app);
    let start = Transform::from_xyz(0.0, 1.5, 0.0).with_rotation(Quat::from_rotation_y(0.5));
    let hero = spawn(&mut app, (Character::default(), start));
    run(&mut app, 64);
    let state = *app.world().get::<CharacterState>(hero).unwrap();
    assert_eq!(state.ground.map(|ground| ground.body), Some(floor));
    let rest = place(&app, hero).y;
    assert!((rest - 0.92).abs() < 0.01, "it stands at {rest}");
    app.world_mut().get_mut::<Character>(hero).unwrap().walk = Vec3::new(2.0, 0.0, 0.0);
    run(&mut app, 64);
    near(place(&app, hero), Vec3::new(2.0, rest, 0.0), 0.05);
    // Its direction is not the physics' business.
    let turn = app.world().get::<Transform>(hero).unwrap().rotation;
    assert_eq!(turn, start.rotation);
    app.world_mut().get_mut::<Character>(hero).unwrap().walk = Vec3::ZERO;
    app.world_mut().get_mut::<Character>(hero).unwrap().jump = Some(5.0);
    let mut top = 0.0f32;
    for _ in 0..80 {
        app.update();
        top = top.max(place(&app, hero).y - rest);
    }
    assert!((top - 25.0 / (2.0 * 9.81)).abs() < 0.06, "it jumped {top} m high");
    assert!(app.world().get::<Character>(hero).unwrap().jump.is_none());
    // A ball bounces off it, and a ray names it.
    let ball = Collider::ball(0.2).events(true);
    let from = Transform::from_xyz(5.0, rest, 0.0);
    let options = BodyOptions::default().gravity_scale(0.0);
    let ball =
        (RigidBody::Dynamic, ball, from, Velocity::linear(Vec3::new(-5.0, 0.0, 0.0)), options);
    let ball = spawn(&mut app, ball);
    run(&mut app, 64);
    assert!(place(&app, ball).x > 2.3, "it is at {}", place(&app, ball));
    let heard = app.world().resource::<Heard>();
    assert!(heard.began.iter().any(|hit| hit.0.bodies.contains(&hero)), "{:?}", heard.began);
    let hit = physics(&app)
        .cast_ray(Vec3::new(2.0, 9.0, 0.0), Vec3::NEG_Y, 9.0, &Seen::default())
        .unwrap()
        .unwrap();
    assert_eq!(hit.body, hero);
    // Put it elsewhere.
    app.world_mut().get_mut::<Transform>(hero).unwrap().translation = Vec3::new(-9.0, 3.0, 0.0);
    run(&mut app, 64);
    near(place(&app, hero), Vec3::new(-9.0, rest, 0.0), 0.02);
    app.world_mut().entity_mut(hero).despawn();
    run(&mut app, 1);
    assert!(physics(&app).body_handle(hero).is_none());
}

#[test]
fn matter_starts_at_its_entity() {
    let mut app = app();
    ground(&mut app);
    let there = Transform::from_xyz(3.0, 0.6, 0.0).with_rotation(Quat::from_rotation_y(0.7));
    let soft = Soft::block(Vec3::ZERO, Vec3::splat(0.5), [3; 3]).unwrap();
    let kinds = [
        Matter::sand(Grains::default(), Vec3::splat(0.6)),
        Matter::slime(Slime::default(), Vec3::splat(0.5)),
        Matter::soft(soft),
    ];
    for kind in kinds {
        let matter = spawn(&mut app, (kind, there));
        run(&mut app, 1);
        let middle = |app: &App| {
            let points = physics(app).points(matter).unwrap();
            points.positions.iter().sum::<Vec3>() / points.positions.len() as f32
        };
        near(middle(&app), there.translation, 0.03);
        run(&mut app, 100);
        let rest = middle(&app);
        assert!(rest.y < 0.4 && rest.y > 0.05, "it lies at {rest}");
        app.world_mut().entity_mut(matter).despawn();
        run(&mut app, 1);
        assert!(physics(&app).points(matter).is_none());
    }
    // A flag hangs from a bar.
    let bar = (RigidBody::Fixed, Collider::cuboid(0.1, 0.1, 0.1));
    let bar = spawn(&mut app, (bar, Transform::from_xyz(0.0, 5.0, 0.0)));
    let mut soft = Soft::block(Vec3::ZERO, Vec3::splat(0.3), [2; 3]).unwrap();
    soft.young = 2.0e5;
    let block = spawn(&mut app, (Matter::soft(soft), Transform::from_xyz(0.0, 4.7, 0.0)));
    run(&mut app, 1);
    let first = physics(&app).points(block).unwrap().positions[0];
    physics_mut(&mut app).pin_point(block, 0, Some(bar), first - Vec3::new(0.0, 5.0, 0.0)).unwrap();
    run(&mut app, 128);
    near(physics(&app).points(block).unwrap().positions[0], first, 0.02);
}

#[test]
fn levels_come_from_meshes() {
    let mut app = app();
    let mesh = Mesh::from(Cuboid::new(6.0, 1.0, 6.0));
    spawn(&mut app, (Collider::surface(&mesh).unwrap(), Transform::from_xyz(0.0, -0.5, 0.0)));
    let hull = Collider::hull_around(&Mesh::from(Cuboid::new(0.4, 0.4, 0.4))).unwrap();
    let from = Transform::from_xyz(-2.0, 0.2, 0.3);
    let slides = Velocity::linear(Vec3::new(3.0, 0.0, 0.0));
    let body = spawn(&mut app, (RigidBody::Dynamic, hull.friction(0.0), from, slides));
    run(&mut app, 65);
    // Nothing caught it where two triangles meet.
    near(place(&app, body), Vec3::new(1.0, 0.2, 0.3), 0.02);
}

#[test]
fn a_collider_joins_the_body_that_comes_later() {
    let mut app = floating();
    let parent = spawn(&mut app, Transform::from_xyz(0.0, 5.0, 0.0));
    let part = app.world_mut().spawn((Collider::ball(0.5), ChildOf(parent))).id();
    run(&mut app, 2);
    assert_eq!(physics(&app).body(part).unwrap().mass(), 0.0);
    app.world_mut().entity_mut(parent).insert(RigidBody::Dynamic);
    run(&mut app, 2);
    let physics = physics(&app);
    assert!(physics.body(parent).unwrap().mass() > 100.0);
    assert!(physics.body(part).is_none(), "it stood alone before");
    assert_eq!(physics.world().bodies().count(), 1);
}

#[test]
fn bodies_below_a_scaled_entity_are_where_the_physics_says() {
    let mut app = floating();
    let turn = Quat::from_rotation_z(0.5);
    let place = Transform::from_xyz(1.0, 2.0, 3.0).with_rotation(turn).with_scale(Vec3::splat(2.0));
    let parent = spawn(&mut app, place);
    let velocity = Velocity::linear(Vec3::new(3.0, 1.0, 0.0));
    let body =
        (RigidBody::Dynamic, Collider::ball(0.5), velocity, Transform::from_xyz(1.0, 0.0, 0.0));
    let body = app.world_mut().spawn((body, NoInterpolation, ChildOf(parent))).id();
    run(&mut app, 64);
    let there = physics(&app).body(body).unwrap().pose().translation;
    near(there, place.transform_point(Vec3::X) + velocity.linear, 0.05);
    let drawn = *app.world().get::<Transform>(body).unwrap();
    near(place.transform_point(drawn.translation), there, 1.0e-4);
}
