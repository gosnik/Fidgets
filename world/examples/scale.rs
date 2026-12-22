//! How long steps take in worlds of boxes. Arguments: threads (0 lets the
//! machine decide), steps per second, substeps.

use fidgets::{Body, Collider, Settings, Shape, Vec3, World};
use std::time::Duration;

fn main() {
    let mut arguments =
        std::env::args().skip(1).map(|value| value.parse::<u32>().expect("a number"));
    let threads = arguments.next().unwrap_or(0) as usize;
    let rate = arguments.next().unwrap_or(240);
    let substeps = arguments.next().unwrap_or(4);
    let cases = [
        ("apart", 20, 1, 0.6),
        ("apart", 64, 1, 0.6),
        ("apart", 128, 1, 0.6),
        ("columns", 20, 5, 0.6),
        ("columns", 40, 5, 0.6),
        ("packed", 12, 10, 0.401),
    ];
    for (name, side, layers, gap) in cases {
        let settings = Settings { substeps, threads, sleep: None, ..Settings::default() };
        let mut world = World::new(settings).unwrap();
        let ground = world.add_body(Body::fixed().position(Vec3::new(0.0, -0.5, 0.0))).unwrap();
        world
            .add_collider(
                ground,
                Collider::new(Shape::cuboid(Vec3::new(200.0, 0.5, 200.0)).unwrap()),
            )
            .unwrap();
        let shape = Shape::cuboid(Vec3::splat(0.2)).unwrap();
        let count = side * side * layers;
        for k in 0..count {
            let place = Vec3::new(
                (k % side) as f32 * gap,
                0.2 + 0.401 * (k / side / side) as f32,
                (k / side % side) as f32 * gap,
            );
            let body = world.add_body(Body::dynamic().position(place)).unwrap();
            world.add_collider(body, Collider::new(shape.clone()).density(1.0 / 0.064)).unwrap();
        }
        for _ in 0..60 {
            world.step(1.0 / rate as f32).unwrap();
        }
        let mut steps: Vec<[Duration; 5]> = (0..200)
            .map(|_| {
                world.step(1.0 / rate as f32).unwrap();
                let t = world.timings();
                [t.total, t.pairs, t.contacts, t.solve, t.finish]
            })
            .collect();
        steps.sort();
        let [total, pairs, contacts, solve, finish] =
            steps[steps.len() / 2].map(|time| time.as_micros());
        println!(
            "{name:8} {count:6} boxes {total:6} us/step: pairs {pairs}, contacts {contacts}, solve {solve}, finish {finish}; {} manifolds",
            world.timings().touching
        );
    }
}
