//! Drops many bodies into a pit in a GPU world, and tells how long steps take,
//! what found no room, and how the pile lies at the end. Arguments: what falls
//! (boxes, hulls, tables or boards), how many, and seconds.

use fidgets::{
    Body, Collider, Pose, Quat, Settings, Shape, Vec3,
    gpu::{Capacity, GpuWorld, Pipelines, request_device},
};
use std::{collections::HashMap, sync::Arc, time::Instant};

fn cuboid(x: f32, y: f32, z: f32) -> Collider {
    Collider::new(Shape::cuboid(Vec3::new(x, y, z)).unwrap())
}

/// The same body as a box, but with 12 corners, or with 5 colliders.
fn parts(kind: &str) -> Vec<Collider> {
    match kind {
        "hulls" => {
            let corner = |k: usize, y: f32| {
                let turn = std::f32::consts::TAU / 6.0 * k as f32;
                Vec3::new(0.23 * turn.cos(), y, 0.23 * turn.sin())
            };
            let corners: Vec<_> = (0..6).flat_map(|k| [corner(k, -0.2), corner(k, 0.2)]).collect();
            vec![Collider::new(Shape::convex_hull(&corners).unwrap())]
        }
        "tables" => {
            let place = |x: f32, y: f32, z: f32| Pose::from_translation(Vec3::new(x, y, z));
            let mut all = vec![cuboid(0.2, 0.05, 0.2).pose(place(0.0, 0.15, 0.0))];
            for (x, z) in [(-0.15, -0.15), (0.15, -0.15), (-0.15, 0.15), (0.15, 0.15)] {
                all.push(cuboid(0.05, 0.15, 0.05).pose(place(x, -0.05, z)));
            }
            all
        }
        _ => vec![cuboid(0.2, 0.2, 0.2)],
    }
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let kind = arguments.next().unwrap_or("boxes".into());
    let count: u32 = arguments.next().map_or(16_000, |value| value.parse().unwrap());
    let seconds: f32 = arguments.next().map_or(12.0, |value| value.parse().unwrap());
    let (device, queue) = pollster::block_on(request_device()).expect("a GPU");
    let pipelines = Arc::new(Pipelines::new(&device));
    let falls = parts(&kind);
    if kind == "hulls" {
        let start = Instant::now();
        pipelines.prepare_hulls();
        println!("ready for hulls after {:.1} s", start.elapsed().as_secs_f64());
    }
    let slots = (count * falls.len() as u32 + 64).min(65_535);
    let capacity = Capacity { pairs: slots * 24, contacts: slots * 9, ..Capacity::bodies(slots) };
    let settings = Settings { substeps: 4, ..Settings::default() };
    let mut world = GpuWorld::new(&device, &queue, &pipelines, settings, capacity).unwrap();
    let side = (f64::from(count).cbrt() * 0.8).ceil() as u32;
    let half = 0.27 * side as f32;
    let fixed = |place: Vec3| Body::fixed().position(place);
    world.add(fixed(Vec3::Y * -0.5), cuboid(half + 2.0, 0.5, half + 2.0)).unwrap();
    for (x, z) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0f32)] {
        let size = Vec3::new(if x == 0.0 { half + 1.0 } else { 0.5 }, 50.0, 0.0);
        let wall = cuboid(size.x, size.y, if z == 0.0 { half + 1.0 } else { 0.5 });
        let away = half + 0.5;
        world.add(fixed(Vec3::new(x * away, 50.0, z * away)), wall).unwrap();
    }
    if kind == "boards" {
        // Each lies under many boxes.
        for k in 0..4 {
            let quarter = 0.5 * half;
            let place =
                Vec3::new((k % 2) as f32 * half - quarter, 0.1, (k / 2) as f32 * half - quarter);
            let board = cuboid(quarter - 0.05, 0.1, quarter - 0.05);
            world.add(Body::dynamic().position(place), board).unwrap();
        }
    }
    let bodies: Vec<_> = (0..count)
        .map(|k| {
            let (x, z, y) = (k % side, k / side % side, k / side / side);
            let middle = 0.5 * (side - 1) as f32;
            let place = Vec3::new(
                0.52 * (x as f32 - middle) + 0.03 * (y % 3) as f32,
                0.6 + 0.6 * y as f32,
                0.52 * (z as f32 - middle) + 0.03 * (y % 2) as f32,
            );
            let turn = Quat::from_scaled_axis(
                0.4 * Vec3::new((k % 7) as f32 - 3.0, (k % 5) as f32 - 2.0, (k % 3) as f32 - 1.0),
            );
            world.add_with(Body::dynamic().position(place).rotation(turn), &falls).unwrap()
        })
        .collect();
    // The first step gets the pipelines ready.
    let start = Instant::now();
    world.step(1.0 / 60.0).unwrap();
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let first = start.elapsed().as_secs_f64() * 1.0e3;
    let mut all = Vec::new();
    let mut lost = [0u64; 4];
    let (mut most, mut colors, mut slowest) = (0, 0, 0.0f64);
    let start = Instant::now();
    let steps = (seconds * 60.0) as u32;
    for _ in 0..steps {
        let step = Instant::now();
        world.step(1.0 / 60.0).unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let took = step.elapsed().as_secs_f64() * 1.0e3;
        slowest = slowest.max(took);
        all.push(took);
        let status = world.status().0;
        let now = [status.lost_neighbors, status.lost_pairs, status.lost_contacts, status.broken];
        lost.iter_mut().zip(now).for_each(|(sum, lost)| *sum += u64::from(lost));
        most = most.max(status.contacts);
        colors = colors.max(status.colors);
    }
    let end = &all[all.len().saturating_sub(60)..];
    let end = end.iter().sum::<f64>() / end.len() as f64;
    let mean = start.elapsed().as_secs_f64() * 1.0e3 / f64::from(steps);
    println!(
        "{count} {kind}: {mean:.2} ms/step, {end:.2} in the last second, slowest {slowest:.1}, first {first:.0}; up to {most} contacts and {colors} colors; lost neighbors, pairs, contacts, broken {lost:?}"
    );
    let states = world.read_states();
    let poses: Vec<Pose> = bodies
        .iter()
        .map(|body| world.pose(*body, &states[body.index as usize]).unwrap())
        .collect();
    let mut cells: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    let cell = |place: Vec3| (place / 0.8).floor().to_array().map(|x| x as i32);
    for (at, pose) in poses.iter().enumerate() {
        cells.entry(cell(pose.translation)).or_default().push(at);
    }
    let mut depths: Vec<f32> = Vec::new();
    for (at, pose) in poses.iter().enumerate() {
        let home = cell(pose.translation);
        let mut depth = 0.0f32;
        for k in 0..27 {
            let near = [home[0] + k % 3 - 1, home[1] + k / 3 % 3 - 1, home[2] + k / 9 - 1];
            for &other in cells.get(&near).into_iter().flatten().filter(|&&other| other > at) {
                for (one, two) in
                    falls.iter().flat_map(|one| falls.iter().map(move |two| (one, two)))
                {
                    let (a, b) = (*pose * one.pose, poses[other] * two.pose);
                    let (one, two) = (&**one.shape.as_parry(), &**two.shape.as_parry());
                    let found = parry3d::query::contact(&a, one, &b, two, 0.0).unwrap();
                    depth = depth.max(found.map_or(0.0, |found| -found.dist));
                }
            }
        }
        depths.push(depth);
    }
    depths.sort_by(f32::total_cmp);
    let share = |part: f32| 1.0e3 * depths[((depths.len() - 1) as f32 * part) as usize];
    let speed = |at: u32| Vec3::from_slice(&states[at as usize].velocity).length();
    let moving = bodies.iter().filter(|body| speed(body.index) > 0.1).count();
    let out = poses
        .iter()
        .filter(|pose| {
            let far = pose.translation.x.abs().max(pose.translation.z.abs());
            pose.translation.y < 0.0 || far > half
        })
        .count();
    let high = poses.iter().map(|pose| pose.translation.y).fold(0.0, f32::max);
    println!(
        "  overlap median {:.2} mm, 99% {:.2} mm, most {:.2} mm; {moving} move, {} sleep, {out} outside, top at {high:.2} m",
        share(0.5),
        share(0.99),
        share(1.0),
        world.status().0.asleep
    );
}
