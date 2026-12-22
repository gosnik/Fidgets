//! Piles come to rest, stay where they were built and fall asleep.
mod common;
use common::*;

/// Build boxes of 0.4 m and check that they rest in time and hardly moved.
fn rests(boxes: &[[f32; 4]], seconds: f32, moved: f32) {
    let mut world = world();
    ground(&mut world);
    let bodies: Vec<BodyHandle> = boxes
        .iter()
        .map(|b| add(&mut world, at(b[0], b[1], b[2]), cuboid(0.2, 0.2, 0.2).density(b[3] / 0.064)))
        .collect();
    run(&mut world, seconds);
    for (b, &body) in boxes.iter().zip(&bodies) {
        let off = position(&world, body).distance(Vec3::new(b[0], b[1], b[2]));
        assert!(off <= moved, "a box moved {off} m");
        assert!(
            world.body(body).unwrap().is_sleeping(),
            "a box still moves at {}",
            velocity(&world, body)
        );
    }
    // What rests keeps still when it is woken, too.
    for _ in 0..120 {
        bodies.iter().for_each(|&body| world.wake(body).unwrap());
        world.step(STEP).unwrap();
        let fastest =
            bodies.iter().map(|&body| velocity(&world, body).length()).fold(0.0, f32::max);
        assert!(
            fastest < if on_gpu() { 0.025 } else { 0.02 },
            "a woken box moves at {fastest} m/s"
        );
    }
}

fn stack(count: usize, slant: f32) -> Vec<[f32; 4]> {
    (0..count).map(|k| [slant * (k % 3) as f32, 0.2 + 0.4 * k as f32, 0.0, 1.0]).collect()
}

#[test]
fn a_stack_of_10_rests() {
    rests(&stack(10, 0.01), 3.0, 0.02);
}

#[test]
fn a_stack_of_30_rests() {
    rests(&stack(30, 0.01), 5.0, 0.08);
}

#[test]
fn a_box_50_times_as_heavy_rests_on_light_ones() {
    let mut boxes = stack(5, 0.0);
    boxes[4][3] = 50.0;
    rests(&boxes, 4.0, 0.04);
}

#[test]
fn a_pyramid_rests() {
    let row = |r: usize| {
        (0..20 - r)
            .map(move |c| [0.41 * (c as f32 + 0.5 * r as f32), 0.2 + 0.4 * r as f32, 0.0, 1.0])
    };
    rests(&(0..20).flat_map(row).collect::<Vec<_>>(), 5.0, 0.03);
}

#[test]
fn a_wall_with_half_bricks_rests() {
    let mut world = world();
    ground(&mut world);
    let mut bricks = Vec::new();
    for row in 0..12 {
        let y = 0.1 + 0.2 * row as f32;
        let mut x = 0.0;
        // Every other row starts and ends with half a brick.
        let widths = if row % 2 == 0 {
            vec![0.4; 10]
        } else {
            [vec![0.2], vec![0.4; 9], vec![0.2]].concat()
        };
        for width in widths {
            let body =
                add(&mut world, at(x + 0.5 * width, y, 0.0), cuboid(0.5 * width - 0.001, 0.1, 0.1));
            bricks.push((body, Vec3::new(x + 0.5 * width, y, 0.0)));
            x += width;
        }
    }
    run(&mut world, 60.0);
    for (body, start) in bricks {
        assert!(world.body(body).unwrap().is_sleeping());
        assert!(position(&world, body).distance(start) < 0.02);
    }
}

#[test]
fn a_heap_that_was_dropped_rests_without_overlap() {
    let mut world = world();
    ground(&mut world);
    let mut bodies = Vec::new();
    for k in 0..120 {
        let place = at(
            (k % 3) as f32 * 0.43 + 0.03 * (k % 5) as f32,
            0.3 + 0.45 * (k / 6) as f32,
            (k / 3 % 2) as f32 * 0.43,
        );
        let shape = match k % 4 {
            0 => cuboid(0.2, 0.2, 0.2),
            1 => ball(0.2),
            2 => Collider::new(Shape::capsule(0.15, 0.12).unwrap()),
            _ => Collider::new(Shape::cylinder(0.15, 0.2).unwrap()),
        };
        // Without it, whatever is round rolls away for good.
        bodies.push(add(&mut world, place.spin_damping(1.0), shape));
    }
    // The last one, a box that rocks on a capsule, takes a minute.
    run(&mut world, 90.0);
    let slow = bodies.iter().filter(|&&body| velocity(&world, body).length() < 0.02).count();
    assert_eq!(slow, bodies.len());
    let overlap = deepest_overlap(&world);
    assert!(overlap < 0.01, "{overlap}");
    assert!(bodies.iter().all(|&body| position(&world, body).y > 0.1));
}
