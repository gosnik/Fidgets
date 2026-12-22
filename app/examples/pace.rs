//! Whether scenes keep up with real time, and what their frames cost:
//!
//! `cargo run --release --example pace -- [fastest|gpu|cpu] [WIDTHxHEIGHT] [SCENE...]`
//!
//! Plays like a 60 Hz screen, off screen. The device finishes the physics and the
//! picture of each frame, so that both can be timed.

use std::time::{Duration, Instant};

use fidgets_app::{
    catalogue::{self, SCENES},
    device::Profile,
    render::Renderer,
    simulation::{Gpu, Play, Setup, Simulation},
};
use fidgets_physics::cpu::LatticeShape;

const FRAME: Duration = Duration::from_nanos(16_666_667);
/// The playground takes two seconds to settle.
const WARMUP: usize = 150;
const FRAMES: usize = 240;

fn main() {
    let mut size = [1100u32, 800];
    let mut on_gpu = true;
    let mut build: fn(Setup) -> _ = Simulation::fastest;
    let mut scenes = Vec::new();
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "fastest" => build = Simulation::fastest,
            "gpu" => build = Simulation::new,
            "cpu" => on_gpu = false,
            text => match text.split_once('x') {
                Some((x, y)) => size = [x, y].map(|side| side.parse().expect("a size")),
                None => scenes.push(text.parse().expect("a scene")),
            },
        }
    }
    if scenes.is_empty() {
        scenes = (0..SCENES).collect();
    }
    let (device, queue, gpu) = pollster::block_on(async {
        let instance = wgpu::Instance::default();
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        });
        let adapter = adapter.await.expect("a graphics device");
        let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
        let gpu = Gpu::new(&device, &queue).await.unwrap();
        (device, queue, gpu)
    });
    let mut renderer = Renderer::new(&device, &queue);
    println!(
        "{:24} {:4} {:>7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}  fault",
        "ms per frame", "on", "x real", "physics", "95%", "worst", "picture", "all", "worst"
    );
    for index in scenes {
        let setup = Setup {
            index,
            gpu: on_gpu.then(|| gpu.clone()),
            lattice: LatticeShape::Cube,
            gpu_lattice: true,
            box3d: false,
            profile: Profile::default(),
        };
        let mut simulation = build(setup).unwrap();
        if index == 9 {
            simulation.nudge().unwrap();
        }
        let camera = catalogue::camera(index);
        let wait = || device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let [mut physics, mut picture, mut all] = [(); 3].map(|()| Vec::with_capacity(FRAMES));
        let mut last = Instant::now();
        let mut begin = (last, None);
        for frame in 0..WARMUP + FRAMES {
            if frame == WARMUP {
                begin = (Instant::now(), simulation.time());
            }
            let start = Instant::now();
            simulation.advance((start - last).as_secs_f64(), false);
            last = start;
            wait();
            let moved = start.elapsed();
            let material = match &simulation.play {
                Play::Device(device) => device.material_skin(true),
                _ => None,
            };
            renderer.draw(&camera, size.map(|side| side as f32), simulation.draw(), material);
            wait();
            let done = start.elapsed();
            if frame >= WARMUP {
                physics.push(moved.as_secs_f64() * 1e3);
                picture.push((done - moved).as_secs_f64() * 1e3);
                all.push(done.as_secs_f64() * 1e3);
            }
            std::thread::sleep(FRAME.saturating_sub(done));
        }
        let wall = begin.0.elapsed().as_secs_f64();
        let pace = begin.1.and_then(|begin| Some((simulation.time()? - begin) / wall));
        for times in [&mut physics, &mut picture, &mut all] {
            times.sort_by(f64::total_cmp);
        }
        let at = |times: &[f64], share: f64| times[((times.len() - 1) as f64 * share) as usize];
        println!(
            "{:2} {:21} {:4} {:>7} {:8.2} {:8.2} {:8.2} {:8.2} {:8.2} {:8.2}  {}",
            index,
            catalogue::name(index).chars().take(21).collect::<String>(),
            if simulation.is_gpu() { "GPU" } else { "CPU" },
            pace.map_or("-".into(), |pace| format!("{pace:.2}")),
            at(&physics, 0.5),
            at(&physics, 0.95),
            at(&physics, 1.0),
            at(&picture, 0.5),
            at(&all, 0.5),
            at(&all, 1.0),
            simulation.fault().unwrap_or("-"),
        );
    }
}
