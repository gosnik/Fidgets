//! An example without a window.

use bevy::{
    camera::RenderTarget,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, save_to_disk},
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
};
use bevy_fidgets::prelude::*;
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

pub fn folder() -> Option<PathBuf> {
    let mut words = std::env::args();
    words.find(|word| word == "--pictures")?;
    Some(words.next().unwrap_or_else(|| ".".into()).into())
}

const FRAME: Duration = Duration::from_nanos(1_000_000_000 / 60);

pub fn run(mut app: App, scene: fn(&mut App), folder: PathBuf) {
    let windows =
        WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() };
    app.add_plugins(DefaultPlugins.set(windows).disable::<bevy::winit::WinitPlugin>())
        .add_plugins(scene)
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME));
    while app.plugins_state() == bevy::app::PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let picture = Image::new_target_texture(1280, 720, TextureFormat::Rgba8UnormSrgb, None);
    let picture = app.world_mut().resource_mut::<Assets<Image>>().add(picture);
    let target = picture.clone();
    app.add_systems(
        PostStartup,
        move |mut commands: Commands, cameras: Query<Entity, With<Camera>>| {
            for camera in &cameras {
                commands.entity(camera).insert(RenderTarget::Image(target.clone().into()));
            }
        },
    );
    let mut times = Vec::new();
    for frame in 0..60 * 16u32 {
        let start = Instant::now();
        app.update();
        times.push(start.elapsed().as_secs_f32() * 1000.0);
        if frame > 60 && times[frame as usize] > 14.0 {
            println!("   frame {frame}: {:.1} ms", times[frame as usize]);
        }
        if let Some(rest) = FRAME.checked_sub(start.elapsed()) {
            std::thread::sleep(rest);
        }
        if frame % 60 == 30 {
            let file = folder.join(format!("picture_{:02}.png", frame / 60));
            let shot = Screenshot::image(picture.clone());
            app.world_mut().spawn(shot).observe(save_to_disk(file));
        }
        if frame % 60 == 59 {
            let mut last = times[times.len() - 60..].to_vec();
            last.sort_by(f32::total_cmp);
            let info = app.world().resource::<Physics>().world().gpu_info().copied();
            let info = info.unwrap_or_default();
            println!(
                "{:2} s: {:.1} ms a frame, at most {:.1}; {} bodies and {} pieces on the GPU, \
                 {} steps late",
                frame / 60 + 1,
                last[30],
                last[59],
                info.bodies,
                info.matter,
                info.delay
            );
        }
    }
}
