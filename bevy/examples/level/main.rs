//! A walk through a level: up some stairs, through a brick wall, and after the
//! rubble into sand and slime.
//!
//! It plays by itself until you touch a key. WASD or the arrows walk, space
//! jumps, a click throws a ball, G shows what the physics sees, R starts anew.
//!
//! ```text
//! cargo run --release --example level
//! cargo run --release --example level -- --pictures <folder>
//! ```
//!
//! The second form opens no window, saves pictures and tells how fast it was.

use bevy::{
    core_pipeline::tonemapping::Tonemapping, input::mouse::AccumulatedMouseMotion, prelude::*,
};
use bevy_fidgets::{
    CharacterGround, FromPhysics, Unwatched,
    fidgets::{CharacterSettings, GpuOptions, Processor, Sleep},
    prelude::*,
};

#[cfg(not(target_family = "wasm"))]
mod pictures;

fn main() {
    let mut app = App::new();
    let window = Window {
        title: "Fidgets".into(),
        // The page has a canvas for it.
        canvas: Some("#level".into()),
        fit_canvas_to_parent: true,
        ..default()
    };
    let windows = WindowPlugin { primary_window: Some(window), ..default() };
    #[cfg(not(target_family = "wasm"))]
    if let Some(folder) = pictures::folder() {
        pictures::run(app, level, folder);
        return;
    }
    app.add_plugins(DefaultPlugins.set(windows)).add_plugins(level);
    app.run();
}

/// Everything but the window.
fn level(app: &mut App) {
    let settings = Settings { sleep: Some(Sleep::default()), ..default() };
    // `--cpu` or `--gpu` lets only one of them work.
    let only = |name: &str| std::env::args().any(|arg| arg == name);
    let processor = match (only("--cpu"), only("--gpu")) {
        (true, _) => Processor::Cpu,
        (_, true) => Processor::Gpu,
        _ => Processor::Auto,
    };
    let gpu = Some(GpuOptions { processor, ..default() });
    app.add_plugins(PhysicsPlugin { gpu, ..PhysicsPlugin::new(settings) })
        .insert_resource(ClearColor(Color::srgb(0.62, 0.75, 0.88)))
        .insert_resource(GlobalAmbientLight { brightness: 350.0, ..default() })
        .init_resource::<Play>()
        .init_resource::<Speed>()
        .add_systems(Startup, (stage, show))
        .add_systems(FixedUpdate, play_by_itself)
        .add_systems(Update, (steer, throw, keys, follow, measure).chain());
}

/// Where it goes until somebody touches a key.
#[derive(Resource, Default)]
struct Play {
    over: bool,
    next: usize,
    /// How long it didn't get on.
    stuck: f32,
}

/// Through the door, up the stairs and through the wall, then across the sand
/// and the slime.
const PATH: [Vec2; 7] = [
    Vec2::new(-4.0, 0.0),
    Vec2::new(0.9, 0.3),
    Vec2::new(1.4, 1.1),
    Vec2::new(3.2, 1.1),
    Vec2::new(3.2, -1.1),
    Vec2::new(1.4, -1.1),
    Vec2::new(1.4, 1.1),
];

/// Goes when the level starts anew.
#[derive(Component)]
struct Piece;

#[derive(Component)]
struct Walker;

#[derive(Component)]
struct Eye {
    turn: f32,
    height: f32,
    at: Vec3,
}

const STAIR: f32 = 0.2;
const PLATFORM: f32 = 4.0 * STAIR;
/// Bottom of the basins behind the platform.
const DEEP: f32 = -1.0;

type Paints<'w> = (ResMut<'w, Assets<Mesh>>, ResMut<'w, Assets<PhysicsMaterial>>);

fn paint(color: Srgba, roughness: f32) -> PhysicsMaterial {
    physics_material(StandardMaterial {
        base_color: color.into(),
        perceptual_roughness: roughness,
        ..default()
    })
}

fn stage(mut commands: Commands, (mut meshes, mut materials): Paints) {
    let cube = meshes.add(Cuboid::default());
    let grass = materials.add(paint(Srgba::rgb(0.36, 0.5, 0.26), 1.0));
    let stone = materials.add(paint(Srgba::rgb(0.55, 0.55, 0.58), 0.9));

    // What stands still: from corner to corner.
    let mut block = |low: [f32; 3], high: [f32; 3], material: &Handle<PhysicsMaterial>| {
        let (low, high) = (Vec3::from(low), Vec3::from(high));
        let size = high - low;
        commands.spawn((
            Piece,
            Collider::cuboid(1.0, 1.0, 1.0).friction(0.8),
            Transform::from_translation(0.5 * (low + high)).with_scale(size),
            Mesh3d(cube.clone()),
            MeshMaterial3d(material.clone()),
        ));
    };
    block([-14.0, -2.0, -8.0], [-7.0, 0.0, 8.0], &grass);
    block([-7.0, -2.0, -8.0], [8.0, DEEP, 8.0], &grass);
    for k in 0..4 {
        let from = -7.0 + 0.45 * k as f32;
        let end = if k == 3 { 0.0 } else { from + 0.45 };
        block([from, DEEP, -2.2], [end, STAIR * (k + 1) as f32, 2.2], &stone);
    }
    // The basins: sand on the right hand, slime on the left.
    for z in [-2.2, -0.075, 2.05] {
        block([0.0, DEEP, z], [4.0, -0.05, z + 0.15], &stone);
    }
    block([4.0, DEEP, -2.2], [4.15, -0.05, 2.2], &stone);

    // A wall of loose bricks across the platform.
    let size = Vec3::new(0.24, 0.24, 0.5);
    let brick = Collider::cuboid(size.x, size.y, size.z).density(220.0).friction(0.5);
    let bricks = [0.42, 0.5, 0.58].map(|red| materials.add(paint(Srgba::rgb(red, 0.2, 0.13), 0.9)));
    let mesh = meshes.add(Cuboid::from_size(size));
    let half = meshes.add(Cuboid::new(size.x, size.y, 0.5 * size.z));
    for row in 0..9u32 {
        for k in 0..9u32 {
            let odd = row % 2 == 1;
            if !odd && k == 8 {
                continue;
            }
            // Every other row ends with halves.
            let short = odd && (k == 0 || k == 8);
            let mut z = (k as f32 - 3.5) * size.z - if odd { 0.5 * size.z } else { 0.0 };
            if short {
                z += if k == 0 { 0.25 * size.z } else { -0.25 * size.z };
            }
            let y = PLATFORM + (row as f32 + 0.5) * size.y;
            let collider = match short {
                true => Collider::cuboid(size.x, size.y, 0.5 * size.z).density(220.0).friction(0.5),
                false => brick.clone(),
            };
            commands.spawn((
                Piece,
                RigidBody::Dynamic,
                collider,
                Transform::from_xyz(-0.6, y, z),
                Mesh3d(if short { half.clone() } else { mesh.clone() }),
                MeshMaterial3d(bricks[((row * 5 + k * 7) % 3) as usize].clone()),
            ));
        }
    }

    let sand = PhysicsMaterial {
        extension: FromPhysics { size: 1.1, variation: 0.18, ..default() },
        ..paint(Srgba::rgb(0.78, 0.6, 0.34), 1.0)
    };
    let grains = Grains { radius: 0.035, ..default() };
    commands.spawn((
        Piece,
        Unwatched,
        Matter::sand(grains, Vec3::new(3.9, 0.7, 1.9)),
        Transform::from_xyz(2.0, DEEP + 0.4, 1.06),
        MeshMaterial3d(materials.add(sand)),
    ));
    let slime = PhysicsMaterial {
        extension: FromPhysics { size: 1.35, variation: 0.05, ..default() },
        ..paint(Srgba::rgb(0.25, 0.75, 0.3), 0.15)
    };
    commands.spawn((
        Piece,
        Unwatched,
        Matter::slime(Slime { spacing: 0.075, ..default() }, Vec3::new(3.9, 0.65, 1.9)),
        Transform::from_xyz(2.0, DEEP + 0.36, -1.06),
        MeshMaterial3d(materials.add(slime)),
    ));

    // A cushion on the stairs' side, and a door that swings.
    if let Ok(cushion) = Soft::block(Vec3::ZERO, Vec3::new(0.8, 0.5, 0.8), [6, 4, 6]) {
        let soft = Soft { young: 20_000.0, density: 200.0, ..cushion };
        commands.spawn((
            Piece,
            Unwatched,
            Matter::soft(soft),
            Transform::from_xyz(-9.5, 0.6, -2.2),
            MeshMaterial3d(materials.add(paint(Srgba::rgb(0.75, 0.25, 0.45), 0.6))),
        ));
    }
    let post = commands
        .spawn((
            Piece,
            RigidBody::Fixed,
            Collider::cuboid(0.15, 2.2, 0.15),
            Transform::from_xyz(-8.6, 1.1, 0.75),
            Mesh3d(meshes.add(Cuboid::new(0.15, 2.2, 0.15))),
            MeshMaterial3d(stone.clone()),
        ))
        .id();
    let door = commands
        .spawn((
            Piece,
            RigidBody::Dynamic,
            BodyOptions::default().spin_damping(1.0),
            Collider::cuboid(0.08, 1.9, 1.3).density(300.0),
            Transform::from_xyz(-8.6, 1.05, 0.0),
            Mesh3d(meshes.add(Cuboid::new(0.08, 1.9, 1.3))),
            MeshMaterial3d(materials.add(paint(Srgba::rgb(0.45, 0.3, 0.16), 0.8))),
        ))
        .id();
    // Hinges turn about X.
    let upright = Quat::from_rotation_arc(Vec3::X, Vec3::Y);
    let frames = [
        Pose::from_parts(Vec3::new(0.0, -0.05, -0.1), upright),
        Pose::from_parts(Vec3::new(0.0, 0.0, 0.65), upright),
    ];
    commands.spawn((
        Piece,
        Joint::new(JointKind::Hinge { limits: None, motor: None }, [post, door], frames),
    ));

    let settings = CharacterSettings { strength: 2500.0, ..default() };
    let shape = Capsule3d::new(settings.radius, 2.0 * settings.half_length);
    commands.spawn((
        Piece,
        Walker,
        Character::new(settings),
        Transform::from_xyz(-12.0, 0.95, 0.0),
        Mesh3d(meshes.add(shape)),
        MeshMaterial3d(materials.add(paint(Srgba::rgb(0.2, 0.35, 0.7), 0.5))),
        children![(
            // So that one sees where it looks.
            Mesh3d(meshes.add(Cuboid::new(0.2, 0.14, 0.5))),
            MeshMaterial3d(materials.add(paint(Srgba::rgb(0.95, 0.85, 0.3), 0.4))),
            Transform::from_xyz(0.27, 0.62, 0.0),
        )],
    ));
}

/// What stays when the level starts anew.
fn show(mut commands: Commands, mut time: ResMut<Time<Virtual>>) {
    // Rather slow down than take many steps in a frame that is late already.
    time.set_max_delta(std::time::Duration::from_millis(50));
    commands.spawn((
        DirectionalLight { illuminance: 9000.0, shadow_maps_enabled: true, ..default() },
        bevy::light::CascadeShadowConfigBuilder {
            maximum_distance: 30.0,
            first_cascade_far_bound: 9.0,
            ..default()
        }
        .build(),
        Transform::from_xyz(-3.0, 7.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Camera3d::default(),
        Tonemapping::AcesFitted,
        Eye { turn: 0.6, height: 0.5, at: Vec3::new(-12.0, 1.0, 0.0) },
        Transform::default(),
    ));
    commands.spawn((
        Text::default(),
        TextFont { font_size: FontSize::Px(15.0), ..default() },
        TextColor(Color::srgb(0.08, 0.1, 0.12)),
        Node { position_type: PositionType::Absolute, left: px(12), top: px(10), ..default() },
    ));
}

fn play_by_itself(
    time: Res<Time>,
    mut play: ResMut<Play>,
    mut walkers: Query<(&mut Character, &Transform, &CharacterState), With<Walker>>,
) {
    if play.over {
        return;
    }
    for (mut walker, place, state) in &mut walkers {
        let way = PATH[play.next] - place.translation.xz();
        if way.length() < 0.3 {
            // Around the basins for ever.
            play.next = if play.next + 1 == PATH.len() { 3 } else { play.next + 1 };
        }
        let way = 2.5 * way.normalize_or_zero();
        walker.walk = Vec3::new(way.x, 0.0, way.y);
        let gets_on = state.velocity.dot(walker.walk) > 1.0;
        play.stuck = if gets_on { 0.0 } else { play.stuck + time.delta_secs() };
        if play.stuck > 0.4 && play.next > 1 && state.ground.is_some() {
            walker.jump = Some(4.0);
            play.stuck = 0.0;
        }
    }
}

fn steer(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    mut play: ResMut<Play>,
    mut walkers: Query<(&mut Character, &mut Transform, &CharacterState), With<Walker>>,
    mut eyes: Query<&mut Eye>,
) {
    let held = |a: KeyCode, b: KeyCode| f32::from(u8::from(keys.pressed(a) || keys.pressed(b)));
    let ahead = held(KeyCode::KeyW, KeyCode::ArrowUp) - held(KeyCode::KeyS, KeyCode::ArrowDown);
    let aside = held(KeyCode::KeyD, KeyCode::ArrowRight) - held(KeyCode::KeyA, KeyCode::ArrowLeft);
    let jump = keys.just_pressed(KeyCode::Space);
    if ahead != 0.0 || aside != 0.0 || jump {
        play.over = true;
    }
    let Ok(mut eye) = eyes.single_mut() else { return };
    if mouse.pressed(MouseButton::Right) {
        eye.turn -= 0.005 * motion.delta.x;
        eye.height = (eye.height + 0.004 * motion.delta.y).clamp(0.05, 1.3);
    }
    for (mut walker, mut place, state) in &mut walkers {
        if play.over {
            let turn = Quat::from_rotation_y(eye.turn);
            walker.walk = 3.0 * (turn * Vec3::new(ahead, 0.0, aside)).normalize_or_zero();
            if jump && state.ground.is_some() {
                walker.jump = Some(4.5);
            }
        }
        let walk = walker.walk;
        if walk != Vec3::ZERO {
            let goal = Quat::from_rotation_y(-walk.z.atan2(walk.x));
            place.rotation = place.rotation.slerp(goal, 0.15);
        }
    }
}

/// Where the camera is behind what it looks at.
fn behind(eye: &Eye) -> Vec3 {
    let (up, out) = eye.height.sin_cos();
    Quat::from_rotation_y(eye.turn) * Vec3::new(-out, up, 0.0)
}

fn throw(
    mut commands: Commands,
    mouse: Res<ButtonInput<MouseButton>>,
    eyes: Query<(&Eye, &Transform)>,
    (mut meshes, mut materials): Paints,
) {
    let Ok((eye, place)) = eyes.single() else { return };
    if mouse.just_pressed(MouseButton::Left) {
        commands.spawn((
            Piece,
            RigidBody::Dynamic,
            Collider::ball(0.18).density(2000.0),
            Velocity::linear(-14.0 * behind(eye) + 2.0 * Vec3::Y),
            Transform::from_translation(place.translation),
            Mesh3d(meshes.add(Sphere::new(0.18))),
            MeshMaterial3d(materials.add(paint(Srgba::rgb(0.15, 0.15, 0.18), 0.3))),
        ));
    }
}

fn keys(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut gizmos: ResMut<GizmoConfigStore>,
    mut play: ResMut<Play>,
    pieces: Query<Entity, (With<Piece>, Without<ChildOf>)>,
    paints: Paints,
) {
    if keys.just_pressed(KeyCode::KeyG) {
        let (config, _) = gizmos.config_mut::<PhysicsGizmos>();
        config.enabled = !config.enabled;
    }
    if keys.just_pressed(KeyCode::KeyR) {
        for piece in &pieces {
            commands.entity(piece).despawn();
        }
        *play = Play::default();
        stage(commands, paints);
    }
}

fn follow(
    time: Res<Time>,
    physics: Res<Physics>,
    walkers: Query<(Entity, &Transform), With<Walker>>,
    mut eyes: Query<(&mut Eye, &mut Transform), Without<Walker>>,
) {
    let (Ok((walker, place)), Ok((mut eye, mut camera))) = (walkers.single(), eyes.single_mut())
    else {
        return;
    };
    let goal = place.translation + 0.4 * Vec3::Y;
    let at = eye.at.lerp(goal, 1.0 - (-6.0 * time.delta_secs()).exp());
    eye.at = at;
    // Nothing that stands still comes in between.
    let out = behind(&eye);
    let without = [walker];
    let distance = Dir3::new(out).ok().and_then(|out| {
        let hits = physics.cast_ray_all(at, *out, 6.5, &Seen::without(&without)).ok()?;
        let fixed =
            hits.iter().filter(|hit| physics.body(hit.body).is_some_and(|body| body.mass() == 0.0));
        fixed.map(|hit| hit.distance).reduce(f32::min)
    });
    let distance = distance.map_or(6.5, |distance| (distance - 0.2).max(1.0));
    *camera = Transform::from_translation(at + distance * out).looking_at(at, Vec3::Y);
}

/// The frames of the last second.
#[derive(Resource, Default)]
struct Speed {
    frames: u32,
    time: f32,
    longest: f32,
}

fn measure(
    time: Res<Time<Real>>,
    physics: Res<Physics>,
    mut speed: ResMut<Speed>,
    mut texts: Query<&mut Text>,
    walkers: Query<&CharacterState>,
    matter: Query<&Matter>,
) {
    speed.frames += 1;
    speed.time += time.delta_secs();
    speed.longest = speed.longest.max(time.delta_secs());
    if speed.time < 1.0 {
        return;
    }
    let Speed { frames, time, longest } = std::mem::take(&mut *speed);
    let info = physics.world().gpu_info().copied().unwrap_or_default();
    let on = walkers.iter().find_map(|state| state.ground);
    let ground = on.map_or("nothing".into(), |CharacterGround { body, .. }| body.to_string());
    let bodies = physics.world().bodies().count();
    let text = format!(
        "{:.0} frames/s, longest {:.0} ms\n{bodies} bodies, {} on the GPU\n\
         {} points, {} pieces on the GPU, {} steps late\nstands on {ground}",
        frames as f32 / time,
        1000.0 * longest,
        info.bodies,
        matter.iter().map(Matter::point_count).sum::<usize>(),
        info.matter,
        info.delay,
    );
    #[cfg(target_family = "wasm")]
    info!("{text}");
    for mut old in &mut texts {
        old.0.clone_from(&text);
    }
}
