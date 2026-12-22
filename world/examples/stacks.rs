//! How well piles of boxes stand: mean and largest speed, and how far any
//! box is from where it started. Arguments: steps per second, substeps.

use fidgets::{Body, Collider, Settings, Shape, Vec3, World};

fn main() {
    let mut arguments =
        std::env::args().skip(1).map(|value| value.parse::<u32>().expect("a number"));
    let rate = arguments.next().unwrap_or(60);
    let substeps = arguments.next().unwrap_or(4);
    let row = |count: usize, at: &dyn Fn(usize) -> [f32; 4]| (0..count).map(at).collect::<Vec<_>>();
    let cases = [
        ("stack 10", row(10, &|k| [0.0, 0.2 + 0.4 * k as f32, 0.0, 1.0])),
        ("stack 30", row(30, &|k| [0.0, 0.2 + 0.4 * k as f32, 0.0, 1.0])),
        (
            "50x on top",
            row(5, &|k| [0.0, 0.2 + 0.4 * k as f32, 0.0, if k == 4 { 50.0 } else { 1.0 }]),
        ),
        (
            "pyramid 10",
            (0..10)
                .flat_map(|r| {
                    (0..10 - r).map(move |c| {
                        [0.41 * (c as f32 + 0.5 * r as f32), 0.2 + 0.4 * r as f32, 0.0, 1.0]
                    })
                })
                .collect(),
        ),
        (
            "cube 6",
            row(216, &|k| {
                [
                    (k % 6) as f32 * 0.401,
                    0.2 + 0.4 * (k / 36) as f32,
                    (k / 6 % 6) as f32 * 0.401,
                    1.0,
                ]
            }),
        ),
        (
            "rough",
            row(60, &|k| {
                let [x, z] = [
                    (k % 3) as f32 * 0.43 + 0.03 * (k % 5) as f32,
                    (k / 3 % 2) as f32 * 0.43 - 0.02 * (k % 7) as f32,
                ];
                [x, 0.25 + 0.45 * (k / 6) as f32, z, 1.0]
            }),
        ),
    ];
    for (name, boxes) in cases {
        let mut world = World::new(Settings { substeps, ..Settings::default() }).unwrap();
        let ground = world.add_body(Body::fixed().position(Vec3::new(0.0, -0.5, 0.0))).unwrap();
        world
            .add_collider(ground, Collider::new(Shape::cuboid(Vec3::new(10.0, 0.5, 10.0)).unwrap()))
            .unwrap();
        let shape = Shape::cuboid(Vec3::splat(0.2)).unwrap();
        let bodies: Vec<_> = boxes
            .iter()
            .map(|b| {
                let body =
                    world.add_body(Body::dynamic().position(Vec3::new(b[0], b[1], b[2]))).unwrap();
                world
                    .add_collider(body, Collider::new(shape.clone()).density(b[3] / 0.064))
                    .unwrap();
                body
            })
            .collect();
        print!("{name:12}");
        let mut asleep = None;
        for seconds in [2, 4, 4] {
            let (mut sum, mut most) = (0.0, 0.0f32);
            for step in 0..seconds * rate {
                world.step(1.0 / rate as f32).unwrap();
                let fastest = bodies
                    .iter()
                    .map(|&b| world.body(b).unwrap().velocity().length())
                    .fold(0.0, f32::max);
                sum += fastest;
                most = most.max(fastest);
                if asleep.is_none() && bodies.iter().all(|&b| world.body(b).unwrap().is_sleeping())
                {
                    asleep = Some((seconds, step as f32 / rate as f32));
                }
            }
            let off = boxes
                .iter()
                .zip(&bodies)
                .map(|(b, &body)| {
                    (world.body(body).unwrap().pose().translation - Vec3::new(b[0], b[1], b[2]))
                        .length()
                })
                .fold(0.0, f32::max);
            print!("  {:.4}/{most:.3}/{off:.3}", sum / (seconds * rate) as f32);
        }
        println!("  asleep {asleep:?}");
    }
}
