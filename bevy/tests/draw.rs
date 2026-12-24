//! Draws without a window, and looks at the pictures.
#![cfg(feature = "render")]

use bevy::{
    camera::{Exposure, RenderTarget, ScalingMode},
    core_pipeline::tonemapping::Tonemapping,
    image::Image,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
};
use bevy_fidgets::{fidgets, prelude::*, *};
use fidgets::{GpuOptions, Processor};
use std::{sync::Mutex, time::Duration};

const SIZE: UVec2 = UVec2::new(256, 256);
const STEP: Duration = Duration::from_micros(15_625);

#[derive(Resource, Default)]
struct Picture(Option<Vec<[u8; 4]>>);

#[derive(Resource)]
struct Canvas(Handle<Image>);

/// A GPU and a driver don't get faster by many apps at once.
static ONE: Mutex<()> = Mutex::new(());

/// Looks down from above on 8 x 8 m.
fn app(processor: Processor, frame: Duration) -> App {
    let mut app = App::new();
    let windows =
        WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() };
    let gpu = GpuOptions { processor, wait: true, ..default() };
    let settings = Settings { sleep: None, gravity: Vec3::ZERO, ..Settings::default() };
    app.add_plugins(DefaultPlugins.set(windows).disable::<bevy::winit::WinitPlugin>())
        .add_plugins(PhysicsPlugin { gpu: Some(gpu), ..PhysicsPlugin::new(settings) })
        .insert_resource(TimeUpdateStrategy::ManualDuration(frame))
        .insert_resource(GlobalAmbientLight { brightness: 1000.0, ..default() })
        .init_resource::<Picture>();
    while app.plugins_state() == bevy::app::PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let canvas = Image::new_target_texture(SIZE.x, SIZE.y, TextureFormat::Rgba8UnormSrgb, None);
    let canvas = app.world_mut().resource_mut::<Assets<Image>>().add(canvas);
    app.insert_resource(Canvas(canvas.clone()));
    app.world_mut().spawn((
        Camera3d::default(),
        RenderTarget::Image(canvas.into()),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::Fixed { width: 8.0, height: 8.0 },
            ..OrthographicProjection::default_3d()
        }),
        Exposure::default(),
        Tonemapping::None,
        Msaa::Off,
        Transform::from_xyz(0.0, 10.0, 0.0).looking_at(Vec3::ZERO, Vec3::NEG_Z),
    ));
    app
}

fn picture(app: &mut App) -> Vec<[u8; 4]> {
    // Whatever is drawn from now on doesn't move.
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    let canvas = app.world().resource::<Canvas>().0.clone();
    for try_ in 0..300 {
        if try_ == 60 {
            // The pipelines are ready by now.
            let keep = |shot: On<ScreenshotCaptured>, mut picture: ResMut<Picture>| {
                let data = shot.image.data.as_ref().unwrap();
                picture.0 = Some(data.as_chunks().0.to_vec());
            };
            app.world_mut().spawn(Screenshot::image(canvas.clone())).observe(keep);
        }
        app.update();
        if let Some(picture) = app.world_mut().resource_mut::<Picture>().0.take() {
            return picture;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("no picture came");
}

fn material(app: &mut App, material: PhysicsMaterial) -> MeshMaterial3d<PhysicsMaterial> {
    MeshMaterial3d(app.world_mut().resource_mut::<Assets<PhysicsMaterial>>().add(material))
}

fn unlit(color: Color) -> PhysicsMaterial {
    physics_material(StandardMaterial { base_color: color, unlit: true, ..default() })
}

/// The center of what is mostly red, green or blue, in m, and its area in m².
fn blob(picture: &[[u8; 4]], channel: usize) -> (Vec2, f32) {
    let (mut sum, mut count) = (Vec2::ZERO, 0.0);
    for (at, pixel) in picture.iter().enumerate() {
        let rest = (0..3).filter(|&k| k != channel).map(|k| pixel[k]).max().unwrap();
        if pixel[channel] > 100 && rest < pixel[channel] / 2 {
            let (x, y) = (at as u32 % SIZE.x, at as u32 / SIZE.x);
            sum += (Vec2::new(x as f32, y as f32) + 0.5) / SIZE.x as f32 * 8.0 - 4.0;
            count += 1.0;
        }
    }
    let pixel = 8.0 / SIZE.x as f32;
    (sum / f32::max(count, 1.0), count * pixel * pixel)
}

fn save(name: &str, picture: &[[u8; 4]]) {
    let Ok(folder) = std::env::var("FIDGETS_PICTURES") else { return };
    let mut data = format!("P6 {} {} 255\n", SIZE.x, SIZE.y).into_bytes();
    data.extend(picture.iter().flat_map(|pixel| &pixel[..3]));
    std::fs::write(format!("{folder}/{name}.ppm"), data).unwrap();
}

/// A turning body with an offset center of mass, a scale and a child, on both
/// processors, between two steps.
fn bodies(processor: Processor) -> (App, Entity) {
    let mut app = app(processor, STEP);
    let [red, green, blue] =
        [Color::srgb(1.0, 0.0, 0.0), Color::srgb(0.0, 1.0, 0.0), Color::srgb(0.0, 0.0, 1.0)]
            .map(|color| material(&mut app, unlit(color)));
    let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
    let boxy = meshes.add(Cuboid::new(1.0, 1.0, 1.0));
    let small = meshes.add(Cuboid::new(0.4, 0.4, 0.4));
    let body = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(1.0, 1.0, 1.0),
            Velocity { linear: Vec3::new(1.5, 0.0, -1.0), angular: Vec3::Y * 2.0 },
            Transform::from_xyz(-2.0, 0.0, 1.0).with_scale(Vec3::new(2.0, 1.0, 1.0)),
            Mesh3d(boxy.clone()),
            red,
            children![(
                Collider::cuboid(0.4, 0.4, 0.4),
                Transform::from_xyz(0.9, 0.0, 0.8).with_rotation(Quat::from_rotation_y(0.3)),
                Mesh3d(small),
                green,
            )],
        ))
        .id();
    app.world_mut().spawn((
        RigidBody::Dynamic,
        Collider::cuboid(1.0, 1.0, 1.0),
        Velocity::linear(Vec3::Z * 8.0),
        NoInterpolation,
        Transform::from_xyz(3.0, 0.0, -3.5),
        Mesh3d(boxy),
        blue,
    ));
    for _ in 0..40 {
        app.update();
    }
    // Half a step further.
    app.insert_resource(TimeUpdateStrategy::ManualDuration(STEP / 2));
    app.update();
    (app, body)
}

#[test]
fn bodies_look_the_same_from_both_processors() {
    let _one = ONE.lock().unwrap_or_else(|lock| lock.into_inner());
    let pictures = [Processor::Cpu, Processor::Gpu].map(|processor| {
        let (mut app, body) = bodies(processor);
        let physics = app.world().resource::<Physics>();
        let there = physics.world().is_on_gpu(physics.body_handle(body).unwrap());
        assert_eq!(there, processor == Processor::Gpu);
        // So that the picture can't come from there.
        let hide = |mut places: Query<&mut GlobalTransform, With<Mesh3d>>| {
            for mut place in &mut places {
                *place = GlobalTransform::from_xyz(100.0, 0.0, 0.0);
            }
        };
        if there {
            app.add_systems(PostUpdate, hide.after(TransformSystems::Propagate));
        }
        let picture = picture(&mut app);
        save(&format!("bodies_{processor:?}"), &picture);
        picture
    });
    for (channel, area) in [(0, 2.0), (1, 0.32), (2, 1.0)] {
        let [cpu, gpu] = [&pictures[0], &pictures[1]].map(|picture| blob(picture, channel));
        assert!((cpu.1 - area).abs() < 0.06 * area + 0.02, "{channel}: {cpu:?}");
        assert!(cpu.0.distance(gpu.0) < 0.01, "{channel}: {cpu:?} {gpu:?}");
        assert!((cpu.1 - gpu.1).abs() < 0.02, "{channel}: {cpu:?} {gpu:?}");
    }
    let differ = pictures[0].iter().zip(&pictures[1]).filter(|(cpu, gpu)| cpu != gpu).count();
    assert!(differ < 20, "{differ} pixels differ");
    // The first frame takes no time. Half a step would be 6 cm more or less.
    let (blue, _) = blob(&pictures[1], 2);
    assert!((blue.y - (-3.5 + 39.0 / 8.0)).abs() < 0.03, "{blue}");
}

/// 3 balls of sand, 2 of slime and a cushion.
fn matter(processor: Processor) -> App {
    let mut app = app(processor, STEP);
    let ball = FromPhysics::default();
    let [red, green, blue] =
        [Color::srgb(1.0, 0.0, 0.0), Color::srgb(0.0, 1.0, 0.0), Color::srgb(0.0, 0.0, 1.0)]
            .map(|color| material(&mut app, PhysicsMaterial { extension: ball, ..unlit(color) }));
    let grains = Grains { radius: 0.4, ..default() };
    let row = [-1.0, 0.0, 1.0].map(|x| Vec3::new(x, 0.0, 0.0)).to_vec();
    app.world_mut().spawn((Matter::Grains(grains, row), Transform::from_xyz(-2.0, 0.0, -2.5), red));
    let slime = Slime { spacing: 0.5, ..default() };
    let pair = vec![Vec3::ZERO, Vec3::X * 3.0];
    app.world_mut().spawn((Matter::Slime(slime, pair), Transform::from_xyz(0.0, 0.0, 3.0), green));
    let cushion = Soft::block(Vec3::ZERO, Vec3::new(1.0, 0.5, 2.0), [4, 2, 8]).unwrap();
    app.world_mut().spawn((Matter::soft(cushion), Transform::from_xyz(2.0, 0.0, 0.0), blue));
    for _ in 0..20 {
        app.update();
    }
    app
}

#[test]
fn changing_the_grain_material_changes_the_silhouette() {
    let _one = ONE.lock().unwrap_or_else(|lock| lock.into_inner());
    let mut app = app(Processor::Cpu, STEP);
    let red = unlit(Color::srgb(1.0, 0.0, 0.0));
    let plain = material(&mut app, red.clone());
    let mut fine = red;
    fine.extension.grit = 7;
    let fine = material(&mut app, fine);
    let grains = Grains { radius: 1.0, ..default() };
    let id = app
        .world_mut()
        .spawn((Matter::Grains(grains, vec![Vec3::ZERO]), Transform::default(), plain))
        .id();
    for _ in 0..20 {
        app.update();
    }
    let before = picture(&mut app);
    app.world_mut().entity_mut(id).insert(fine);
    let after = picture(&mut app);
    let visible = |pixel: &[u8; 4]| pixel[0] > 100 && pixel[1] < pixel[0] / 2;
    assert!(before.iter().filter(|p| visible(p)).count() > 1000);
    assert!(after.iter().filter(|p| visible(p)).count() > 1000);
    assert!(before.iter().zip(&after).filter(|(a, b)| visible(a) != visible(b)).count() > 100);
}

#[test]
fn matter_is_drawn_from_both_processors() {
    let _one = ONE.lock().unwrap_or_else(|lock| lock.into_inner());
    for processor in [Processor::Cpu, Processor::Gpu] {
        let mut app = matter(processor);
        let info = *app.world().resource::<Physics>().world().gpu_info().unwrap();
        assert_eq!(info.matter, if processor == Processor::Gpu { 3 } else { 0 });
        let picture = picture(&mut app);
        save(&format!("matter_{processor:?}"), &picture);
        let circle = std::f32::consts::PI;
        for (channel, place, area) in [
            (0, Vec2::new(-2.0, -2.5), 3.0 * circle * 0.16),
            (1, Vec2::new(1.5, 3.0), 2.0 * circle * 0.375 * 0.375),
            (2, Vec2::new(2.0, 0.0), 2.0),
        ] {
            let found = blob(&picture, channel);
            assert!(found.0.distance(place) < 0.02, "{processor:?} {channel}: {found:?}");
            assert!((found.1 / area - 1.0).abs() < 0.12, "{processor:?} {channel}: {found:?}");
        }
    }
}

#[cfg(feature = "debug")]
#[test]
fn lines_show_colliders_and_joints() {
    let _one = ONE.lock().unwrap_or_else(|lock| lock.into_inner());
    let mut app = app(Processor::Cpu, STEP);
    let red = Color::srgb(1.0, 0.0, 0.0);
    let blue = Color::srgb(0.0, 0.0, 1.0);
    let mut spawn = |x: f32, collider: Collider| {
        let there = Transform::from_xyz(x, 0.0, 0.0);
        app.world_mut().spawn((RigidBody::Dynamic, collider, there)).id()
    };
    let cone = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(|corner| corner - 0.25);
    let bodies = [
        spawn(-2.0, Collider::ball(1.0)),
        spawn(2.0, Collider::cuboid(2.0, 1.0, 1.0)),
        spawn(20.0, Collider::hull(&cone).unwrap()),
    ];
    let kind = JointKind::Distance { limits: [0.0, 10.0], spring: None };
    let frames = [Pose::IDENTITY, Pose::translation(0.0, 0.0, 3.0)];
    app.world_mut().spawn(Joint::new(kind, [bodies[0], bodies[1]], frames));
    for on in [false, true] {
        let mut store = app.world_mut().resource_mut::<GizmoConfigStore>();
        let (config, look) = store.config_mut::<PhysicsGizmos>();
        config.enabled = on;
        (look.on_cpu, look.joints) = (Some(red), Some(blue));
        app.update();
        app.update();
        let picture = picture(&mut app);
        save("lines_Cpu", &picture);
        let bounds = |channel: usize| {
            let mut bounds = Rect::EMPTY;
            for (at, pixel) in picture.iter().enumerate() {
                let rest = (0..3).filter(|&k| k != channel).map(|k| pixel[k]).max().unwrap();
                if pixel[channel] > 100 && rest < pixel[channel] / 2 {
                    let there = UVec2::new(at as u32 % SIZE.x, at as u32 / SIZE.x).as_vec2();
                    bounds = bounds.union_point((there + 0.5) / SIZE.x as f32 * 8.0 - 4.0);
                }
            }
            bounds
        };
        if !on {
            assert!(bounds(0).is_empty() && bounds(2).is_empty());
            continue;
        }
        let (bodies, joint) = (bounds(0), bounds(2));
        assert!(bodies.min.distance(Vec2::new(-3.0, -1.0)) < 0.08, "{bodies:?}");
        assert!(bodies.max.distance(Vec2::new(3.0, 1.0)) < 0.08, "{bodies:?}");
        assert!(joint.min.distance(Vec2::new(-2.0, 0.0)) < 0.08, "{joint:?}");
        assert!(joint.max.distance(Vec2::new(2.0, 3.0)) < 0.08, "{joint:?}");
    }
}

/// Faces are as bright as they are turned to the light, and what jumps isn't
/// drawn on its way.
#[test]
fn light_and_jumps_are_the_same_from_both_processors() {
    let _one = ONE.lock().unwrap_or_else(|lock| lock.into_inner());
    let found = [Processor::Cpu, Processor::Gpu].map(|processor| {
        let mut app = app(processor, STEP);
        app.world_mut().spawn((
            DirectionalLight { illuminance: 1200.0, ..default() },
            Transform::from_xyz(3.0, 2.0, 0.0).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        let red = material(&mut app, unlit(Color::srgb(1.0, 0.0, 0.0)));
        let green = StandardMaterial {
            base_color: Color::srgb(0.0, 1.0, 0.0),
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        };
        let green = material(&mut app, physics_material(green));
        let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
        let meshes = [meshes.add(Cuboid::default()), meshes.add(Sphere::new(0.5))].map(Mesh3d);
        let [boxy, round] = meshes;
        let body = (RigidBody::Dynamic, Collider::cuboid(1.0, 1.0, 1.0));
        // Stretched, so that its normals don't point away from its center.
        app.world_mut().spawn((
            body.clone(),
            round,
            green,
            Velocity::angular(Vec3::Z * 1.5),
            Transform::from_xyz(2.0, 0.0, 0.0).with_scale(Vec3::new(1.0, 1.5, 2.0)),
        ));
        let jumper = (body, boxy, red, Transform::from_xyz(-3.0, 0.0, -3.0));
        let jumper = app.world_mut().spawn(jumper).id();
        for _ in 0..24 {
            app.update();
        }
        app.world_mut().get_mut::<Transform>(jumper).unwrap().translation.z = 3.0;
        app.update();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(STEP / 2));
        app.update();
        let physics = app.world().resource::<Physics>();
        let there = physics.world().is_on_gpu(physics.body_handle(jumper).unwrap());
        assert_eq!(there, processor == Processor::Gpu);
        let picture = picture(&mut app);
        save(&format!("light_{processor:?}"), &picture);
        let jumped = blob(&picture, 0).0;
        assert!(jumped.distance(Vec2::new(-3.0, 3.0)) < 0.02, "{processor:?}: {jumped}");
        picture
    });
    let shades: Vec<u8> =
        found[0].iter().filter(|p| p[0] < 50 && p[1] > 60).map(|p| p[1]).collect();
    let (dark, bright) = (shades.iter().min().unwrap(), shades.iter().max().unwrap());
    assert!(bright - dark > 40, "from {dark} to {bright}");
    let far = |(cpu, gpu): &(&[u8; 4], &[u8; 4])| (0..3).any(|k| cpu[k].abs_diff(gpu[k]) > 3);
    let differ = found[0].iter().zip(&found[1]).filter(far).count();
    assert!(differ < 20, "{differ} pixels differ");
}
