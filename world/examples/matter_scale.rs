//! How long steps take in worlds with sand, slime and soft bodies. Argument:
//! threads (0 lets the machine decide).

use fidgets::{Body, Collider, Grains, Settings, Shape, Slime, Soft, Vec3, World, fill_box};

fn main() {
    let threads = std::env::args().nth(1).map_or(0, |value| value.parse().expect("a number"));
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
                world.step(1.0 / 60.0).unwrap();
                world.timings().total
            })
            .collect();
        times.sort();
        println!("{name:6} {count:6} points {:6} us/step", times[times.len() / 2].as_micros());
    }
}
