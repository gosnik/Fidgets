//! Time scenes on the GPU and the CPU against real time.
//!
//! `cargo run --release --example scene_timing -- SCENE_FILE...`

use std::time::Instant;

use fidgets_physics::{scene::Scene, GpuContext, RobotGpuContext, SceneWorld, WorldStatus};

/// Wall time to measure each scene for, in s.
const SPAN: f64 = 2.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = pollster::block_on(GpuContext::request())?.0;
    let context = pollster::block_on(RobotGpuContext::new(&base))?;
    println!(
        "{:28} {:>8} {:>9} {:>9} {:>7} {:>9} {:>7}",
        "scene", "dt ms", "steps", "GPU ms", "x real", "CPU ms", "x real"
    );
    for path in std::env::args().skip(1) {
        let scene = Scene::read(&std::fs::read_to_string(&path)?)?;
        let name = std::path::Path::new(&path).file_stem().unwrap_or_default().to_string_lossy();
        let budget = scene.world.timestep * 1.0e3;
        let mut gpu = SceneWorld::new(&context, &scene)?;
        // Things have fallen and touch after this time.
        let warmup = (1.0 / scene.world.timestep).min(1500.0) as u32;
        gpu.advance(warmup)?;
        let before = gpu.world.snapshot()?;
        let start = Instant::now();
        let mut steps = 0;
        while start.elapsed().as_secs_f64() < SPAN && before.status == WorldStatus::Ready {
            gpu.advance(16)?;
            steps += 16;
            gpu.world.snapshot()?;
        }
        let gpu_ms = start.elapsed().as_secs_f64() * 1.0e3 / f64::from(steps.max(1));
        let snapshot = gpu.world.snapshot()?;

        let mut cpu = scene.instantiate()?;
        let mut cpu_ms = 0.0;
        let mut cpu_steps = 0;
        for step in 0.. {
            let start = Instant::now();
            if let Err(error) = cpu.world.step() {
                println!("{name}: CPU step {step}: {error}");
                break;
            }
            if step >= warmup {
                cpu_ms += start.elapsed().as_secs_f64() * 1.0e3;
                cpu_steps += 1;
                if cpu_ms > SPAN * 1.0e3 || cpu_steps >= 2000 {
                    break;
                }
            }
        }
        let cpu_ms = cpu_ms / f64::from(cpu_steps.max(1));
        println!(
            "{name:28} {budget:8.3} {steps:9} {gpu_ms:9.3} {:7.2} {cpu_ms:9.3} {:7.2} {:?} {:?} after {}, {} surface contacts",
            budget / gpu_ms,
            budget / cpu_ms,
            snapshot.status,
            snapshot.failure,
            snapshot.completed_steps,
            snapshot.surface_contacts.len(),
        );
    }
    Ok(())
}
