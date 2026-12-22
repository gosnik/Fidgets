//! What it costs to compute a pile on the GPU and other bodies on the CPU,
//! how late the news are at 60 steps in a second, and what the CPU alone
//! takes.
use fidgets::{gpu::*, *};
use std::{sync::Arc, time::*};

fn scene(world: &mut World, pile: usize, gameplay: usize, home: Home) {
    let ground = world.add_body(Body::fixed().position(Vec3::NEG_Y)).unwrap();
    let floor = Shape::cuboid(Vec3::new(100.0, 1.0, 100.0)).unwrap();
    world.add_collider(ground, Collider::new(floor)).unwrap();
    let shape = Shape::cuboid(Vec3::splat(0.2)).unwrap();
    let side = (pile as f32 / 10.0).sqrt().ceil() as usize;
    let mut add = |place: Vec3, home| {
        let body = world.add_body(Body::dynamic().position(place).home(home)).unwrap();
        world.add_collider(body, Collider::new(shape.clone())).unwrap();
    };
    for k in 0..pile {
        let [x, y, z] = [k % side, k / (side * side), k / side % side].map(|at| at as f32);
        add(Vec3::new(0.42 * x, 0.2 + 0.41 * y, 0.42 * z), home);
    }
    // Dropped onto the pile, so that they lie on it.
    let across = (gameplay as f32).sqrt().ceil() as usize;
    for k in 0..gameplay {
        let [x, z] = [k % across, k / across].map(|at| 0.5 * at as f32);
        add(Vec3::new(x, 5.0, z), Home::Cpu);
    }
}

fn main() {
    let (device, queue) = pollster::block_on(request_device()).unwrap();
    let pipelines = Arc::new(Pipelines::new(&device));
    let step = Duration::from_secs_f64(1.0 / 60.0);
    let settings = Settings { sleep: None, ..Settings::default() };
    for (pile, gameplay) in [(4000, 0), (4000, 200), (16000, 0), (16000, 200), (16000, 1000)] {
        let mut world = World::new(settings).unwrap();
        let options = GpuOptions { processor: Processor::Cpu, ..GpuOptions::default() };
        world.use_gpu(&device, &queue, &pipelines, options).unwrap();
        scene(&mut world, pile, gameplay, Home::Gpu);
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
        }
        // As in a game, with the rest of each frame free.
        let (mut taken, mut delays) = (Vec::new(), [0; 16]);
        for _ in 0..180 {
            let start = Instant::now();
            world.step(1.0 / 60.0).unwrap();
            taken.push(start.elapsed().as_secs_f32() * 1000.0);
            delays[world.gpu_info().unwrap().delay.min(15) as usize] += 1;
            std::thread::sleep(step.saturating_sub(start.elapsed()));
        }
        taken.sort_by(f32::total_cmp);
        let late = delays.iter().enumerate().filter(|(_, count)| **count > 0);
        let late: Vec<_> = late.map(|(late, count)| format!("{count} x {late}")).collect();
        // In a row, which shows what the slower of the two takes.
        let start = Instant::now();
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let row = start.elapsed().as_secs_f32() * 1000.0 / 180.0;
        let mut alone = World::new(settings).unwrap();
        scene(&mut alone, pile, gameplay, Home::Cpu);
        for _ in 0..240 {
            alone.step(1.0 / 60.0).unwrap();
        }
        let start = Instant::now();
        for _ in 0..60 {
            alone.step(1.0 / 60.0).unwrap();
        }
        println!(
            "{pile} boxes on the GPU, {gameplay} on the CPU: the CPU is busy for {:.2} ms \
             (99%: {:.2}), in a row {row:.2} ms a step; steps late: {}; all on the CPU {:.2} ms",
            taken[90],
            taken[178],
            late.join(", "),
            start.elapsed().as_secs_f32() * 1000.0 / 60.0,
        );
    }
}
