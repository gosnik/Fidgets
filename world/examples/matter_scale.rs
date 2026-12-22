//! How long steps take in worlds with sand, slime and soft bodies. Argument:
//! threads (0 lets the machine decide), or `gpu`.

use fidgets::{Body, Collider, Grains, Settings, Shape, Slime, Soft, Vec3, World, fill_box};

fn main() {
    let argument = std::env::args().nth(1).unwrap_or("0".into());
    let gpu = argument == "gpu";
    let threads = if gpu { 0 } else { argument.parse().expect("a number, or gpu") };
    let half = Vec3::new(0.9, 0.5, 0.9);
    for (name, spacing) in [
        ("sand", 0.08),
        ("sand", 0.04),
        ("slime", 0.08),
        ("slime", 0.04),
        ("soft", 0.1),
        ("soft", 0.05),
    ] {
        let mut world =
            World::new(Settings { threads, sleep: None, ..Settings::default() }).unwrap();
        if gpu {
            use_gpu(&mut world);
        }
        let ground = world.add_body(Body::fixed()).unwrap();
        let floor = Collider::new(Shape::half_space(Vec3::Y).unwrap());
        world.add_collider(ground, floor).unwrap();
        for (x, z) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
            let wall = Shape::half_space(Vec3::new(-x, 0.0, -z)).unwrap();
            let body = world.add_body(Body::fixed().position(Vec3::new(x, 0.0, z))).unwrap();
            world.add_collider(body, Collider::new(wall)).unwrap();
        }
        let middle = Vec3::Y * 0.55;
        let points = fill_box(middle - half, middle + half, spacing);
        let matter = match name {
            "sand" => {
                let sand = Grains { radius: 0.5 * spacing, ..Grains::default() };
                world.add_grains(sand, &points)
            }
            "slime" => world.add_slime(Slime { spacing, ..Slime::default() }, &points),
            _ => {
                let cells = (2.0 * half / spacing).round().to_array().map(|count| count as u32);
                world.add_soft(&Soft::block(middle, 2.0 * half, cells).unwrap())
            }
        };
        let count = world.points(matter.unwrap()).unwrap().positions.len();
        for _ in 0..40 {
            world.step(1.0 / 60.0).unwrap();
        }
        let mut times: Vec<_> = (0..60)
            .map(|_| {
                let start = std::time::Instant::now();
                world.step(1.0 / 60.0).unwrap();
                start.elapsed()
            })
            .collect();
        times.sort();
        println!("{name:6} {count:6} points {:6} us/step", times[times.len() / 2].as_micros());
    }
}

/// Each step waits for the GPU, so that its time counts.
#[cfg(feature = "gpu")]
fn use_gpu(world: &mut World) {
    use fidgets::{GpuOptions, Processor, gpu::*};
    let (device, queue) = pollster::block_on(request_device()).unwrap();
    let pipelines = std::sync::Arc::new(Pipelines::new(&device));
    let options = GpuOptions { processor: Processor::Gpu, wait: true, delay: None };
    world.use_gpu(&device, &queue, &pipelines, options).unwrap();
}

#[cfg(not(feature = "gpu"))]
fn use_gpu(_: &mut World) {
    panic!("build with --features gpu");
}
