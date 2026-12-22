//! The parts of the plugin one by one: a motor, a chain, a sensor, what touches
//! what, and a click that pushes.
//!
//! ```text
//! cargo run --release --example toys
//! ```

use bevy::prelude::*;
use bevy_fidgets::prelude::*;

#[cfg(not(target_family = "wasm"))]
#[path = "level/pictures.rs"]
mod pictures;

fn main() {
    let mut app = App::new();
    #[cfg(not(target_family = "wasm"))]
    if let Some(folder) = pictures::folder() {
        pictures::run(app, toys, folder);
        return;
    }
    app.add_plugins(DefaultPlugins).add_plugins(toys).run();
}

fn toys(app: &mut App) {
    app.add_plugins(PhysicsPlugin::default())
        .init_resource::<Caught>()
        .add_systems(Startup, setup)
        .add_systems(FixedUpdate, drop_balls)
        .add_systems(Update, (push, glow, count));
}

#[derive(Component)]
struct Ball;

/// How many balls went fell off the table.
#[derive(Resource, Default)]
struct Caught(u32);

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut paint = |r, g, b| MeshMaterial3d(materials.add(Color::srgb(r, g, b)));
    let (wood, steel) = (paint(0.6, 0.42, 0.25), paint(0.5, 0.52, 0.56));
    let mut cuboid =
        |x, y, z| (Collider::cuboid(x, y, z), Mesh3d(meshes.add(Cuboid::new(x, y, z))));

    // A collider without a body stands still.
    commands.spawn((cuboid(12.0, 0.2, 6.0), wood.clone(), Transform::from_xyz(0.0, -0.1, 0.0)));

    // A paddle that a motor turns: 2 rad/s with up to 200 N·m.
    let post = (RigidBody::Fixed, Transform::from_xyz(-1.0, 1.2, 0.0));
    let post = commands.spawn(post).id();
    let paddle = (RigidBody::Dynamic, cuboid(2.0, 0.1, 1.2), steel.clone());
    let paddle = commands.spawn((paddle, Transform::from_xyz(-1.0, 1.2, 0.0))).id();
    // Hinges turn about the X axis of their frames, here along Z.
    let axis = Pose::from_rotation(Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2));
    let motor = Motor::speed(2.0, 200.0);
    let hinge = JointKind::Hinge { limits: None, motor: Some(motor) };
    commands.spawn(Joint::new(hinge, [post, paddle], [axis; 2]));

    // A chain from the ceiling.
    let top = Vec3::new(2.2, 3.2, 0.0);
    let mut last = commands.spawn((RigidBody::Fixed, Transform::from_translation(top))).id();
    let ball = JointKind::Ball { swing: None, twist: None, spring: None };
    for k in 0..8 {
        let place = Transform::from_translation(top + Vec3::X * (0.15 + 0.3 * k as f32));
        let link = (RigidBody::Dynamic, cuboid(0.28, 0.1, 0.1), steel.clone(), place);
        let link = commands.spawn(link).id();
        let end = if k == 0 { 0.0 } else { 0.15 };
        let frames = [Pose::translation(end, 0.0, 0.0), Pose::translation(-0.15, 0.0, 0.0)];
        commands.spawn(Joint::new(ball, [last, link], frames));
        last = link;
    }

    // It only notices what comes in.
    commands.spawn((
        Collider::cuboid(12.0, 0.5, 6.0).sensor(true),
        Transform::from_xyz(0.0, -2.0, 0.0),
    ));

    commands.spawn((
        DirectionalLight { shadow_maps_enabled: true, ..default() },
        Transform::from_xyz(3.0, 8.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let eye = Transform::from_xyz(0.0, 3.5, 9.0).looking_at(Vec3::Y, Vec3::Y);
    commands.spawn((Camera3d::default(), eye));
    commands.spawn(Text::default());
}

fn drop_balls(
    mut commands: Commands,
    mut steps: Local<u32>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    *steps += 1;
    if !steps.is_multiple_of(32) || *steps > 32 * 60 {
        return;
    }
    let aside = 0.3 * (*steps as f32).sin();
    commands.spawn((
        Ball,
        RigidBody::Dynamic,
        // Balls tell what they touch.
        Collider::ball(0.15).restitution(0.4).events(true),
        Transform::from_xyz(-1.4, 4.0, aside),
        Mesh3d(meshes.add(Sphere::new(0.15))),
        MeshMaterial3d(materials.add(StandardMaterial::default())),
    ));
}

/// Push what is under the pointer.
fn push(
    mouse: Res<ButtonInput<MouseButton>>,
    windows: Query<&Window>,
    cameras: Query<(&Camera, &GlobalTransform)>,
    mut physics: ResMut<Physics>,
) {
    let (Ok(window), Ok((camera, place))) = (windows.single(), cameras.single()) else { return };
    let ray = window.cursor_position().and_then(|at| camera.viewport_to_world(place, at).ok());
    if let Some(ray) = ray
        && mouse.just_pressed(MouseButton::Left)
        && let Ok(Some(hit)) = physics.cast_ray(ray.origin, *ray.direction, 100.0, &Seen::default())
        && let Some(mass) = physics.body(hit.body).map(|body| body.mass())
    {
        // Nothing happens to what stands still.
        let _ = physics.apply_impulse(hit.body, 4.0 * mass * *ray.direction, hit.point);
    }
}

/// The harder a ball hits, the redder it gets.
fn glow(
    mut hits: MessageReader<ContactBegan>,
    balls: Query<&MeshMaterial3d<StandardMaterial>, With<Ball>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for ContactBegan(contact) in hits.read() {
        for ball in balls.iter_many(contact.bodies).flatten() {
            if let Some(mut material) = materials.get_mut(ball) {
                let share = (contact.impulse / 100.0).min(1.0);
                material.base_color = Color::srgb(1.0, 1.0 - share, 1.0 - share);
            }
        }
    }
}

/// What falls off the table is gone.
fn count(
    mut commands: Commands,
    mut fallen: MessageReader<SensorEntered>,
    mut caught: ResMut<Caught>,
    mut texts: Query<&mut Text>,
) {
    for event in fallen.read() {
        commands.entity(event.body).try_despawn();
        caught.0 += 1;
    }
    for mut text in &mut texts {
        **text = format!("Click to push. {} fell off the table.", caught.0);
    }
}
