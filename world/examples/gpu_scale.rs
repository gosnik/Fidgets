//! How long steps take in GPU worlds of boxes, from the start of a step until
//! its result is there, and per step when many follow each other. Arguments:
//! steps per second, substeps.

use fidgets::{
    Body, Collider, Settings, Shape, Vec3,
    gpu::{Capacity, GpuWorld, Pipelines, request_device},
};
use std::{sync::Arc, time::Instant};

fn main() {
    let mut arguments =
        std::env::args().skip(1).map(|value| value.parse::<u32>().expect("a number"));
    let rate = arguments.next().unwrap_or(240);
    let substeps = arguments.next().unwrap_or(4);
    let (device, queue) = pollster::block_on(request_device()).expect("a GPU");
    let pipelines = Arc::new(Pipelines::new(&device));
    let wait = || {
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    let cases = [
        ("apart", 20, 1, 0.6),
        ("apart", 64, 1, 0.6),
        ("apart", 128, 1, 0.6),
        ("columns", 20, 5, 0.6),
        ("columns", 40, 5, 0.6),
        ("packed", 12, 10, 0.401),
        ("packed", 24, 28, 0.401),
        ("packed", 40, 40, 0.401),
    ];
    for (name, side, layers, gap) in cases {
        let count = side * side * layers;
        let settings = Settings { substeps, sleep: None, ..Settings::default() };
        let capacity = Capacity::bodies(count + 1);
        let mut world = GpuWorld::new(&device, &queue, &pipelines, settings, capacity).unwrap();
        let ground = Shape::cuboid(Vec3::new(200.0, 0.5, 200.0)).unwrap();
        world
            .add(Body::fixed().position(Vec3::new(0.0, -0.5, 0.0)), Collider::new(ground))
            .unwrap();
        let shape = Shape::cuboid(Vec3::splat(0.2)).unwrap();
        for k in 0..count {
            let place = Vec3::new(
                (k % side) as f32 * gap,
                0.2 + 0.401 * (k / side / side) as f32,
                (k / side % side) as f32 * gap,
            );
            let collider = Collider::new(shape.clone()).density(1.0 / 0.064);
            world.add(Body::dynamic().position(place), collider).unwrap();
        }
        let dt = 1.0 / rate as f32;
        for _ in 0..60 {
            world.step(dt).unwrap();
            wait();
        }
        let mut alone: Vec<f64> = (0..200)
            .map(|_| {
                let start = Instant::now();
                world.step(dt).unwrap();
                wait();
                start.elapsed().as_secs_f64() * 1.0e6
            })
            .collect();
        alone.sort_by(f64::total_cmp);
        let start = Instant::now();
        for _ in 0..200 {
            world.step(dt).unwrap();
        }
        wait();
        let many = start.elapsed().as_secs_f64() * 1.0e6 / 200.0;
        let status = world.status().0;
        println!(
            "{name:8} {count:6} boxes {:6.0} us/step, {many:6.0} in a row; {} pairs, {} contacts, {} colors, lost {:?}",
            alone[alone.len() / 2],
            status.pairs,
            status.contacts,
            status.colors,
            [status.lost_neighbors, status.lost_pairs, status.lost_contacts, status.broken],
        );
    }
}
