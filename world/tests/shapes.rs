//! Every shape rests on every ground, and slides without catching.
mod common;
use common::*;

fn shapes() -> Vec<(&'static str, Shape, f32)> {
    let corners: Vec<Vec3> = (0..8)
        .map(|k| Vec3::new([-0.3, 0.3][k & 1], [-0.2, 0.2][k >> 1 & 1], [-0.25, 0.25][k >> 2]))
        .collect();
    let side = Pose::from_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
    vec![
        ("ball", Shape::ball(0.3).unwrap(), 0.3),
        ("box", Shape::cuboid(Vec3::new(0.3, 0.2, 0.25)).unwrap(), 0.2),
        ("cylinder", Shape::cylinder(0.2, 0.3).unwrap(), 0.2),
        ("cone", Shape::cone(0.2, 0.3).unwrap(), 0.2),
        (
            "lying cylinder",
            Shape::compound(&[(side, Shape::cylinder(0.3, 0.2).unwrap())]).unwrap(),
            0.2,
        ),
        ("hull", Shape::convex_hull(&corners).unwrap(), 0.2),
        (
            "lying capsule",
            Shape::compound(&[(side, Shape::capsule(0.3, 0.2).unwrap())]).unwrap(),
            0.2,
        ),
        (
            "table",
            Shape::compound(&[
                (Pose::IDENTITY, Shape::cuboid(Vec3::new(0.5, 0.05, 0.5)).unwrap()),
                (
                    Pose::from_translation(Vec3::new(0.4, -0.25, 0.0)),
                    Shape::cuboid(Vec3::new(0.05, 0.2, 0.4)).unwrap(),
                ),
                (
                    Pose::from_translation(Vec3::new(-0.4, -0.25, 0.0)),
                    Shape::cuboid(Vec3::new(0.05, 0.2, 0.4)).unwrap(),
                ),
            ])
            .unwrap(),
            0.45,
        ),
    ]
}

/// A square of `n` × `n` cells around the origin.
fn grid(n: u32, width: f32) -> Shape {
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    for x in 0..=n {
        for z in 0..=n {
            corners.push(Vec3::new(
                (x as f32 / n as f32 - 0.5) * width,
                0.0,
                (z as f32 / n as f32 - 0.5) * width,
            ));
            if x < n && z < n {
                let at = x * (n + 1) + z;
                triangles.extend([[at, at + 1, at + n + 1], [at + 1, at + n + 2, at + n + 1]]);
            }
        }
    }
    Shape::mesh(corners, triangles).unwrap()
}

fn grounds() -> Vec<(&'static str, Shape)> {
    vec![
        ("half-space", Shape::half_space(Vec3::Y).unwrap()),
        ("mesh", grid(40, 20.0)),
        ("height field", Shape::height_field(41, &[0.0; 41 * 41], [20.0, 20.0]).unwrap()),
    ]
}

#[test]
fn every_shape_rests_on_every_ground() {
    for (ground, surface) in grounds() {
        for (name, shape, height) in shapes() {
            let mut world = world();
            add(&mut world, Body::fixed(), Collider::new(surface.clone()));
            let body = add(&mut world, at(0.13, height + 0.05, 0.21), Collider::new(shape));
            run(&mut world, 3.0);
            assert!(
                world.body(body).unwrap().is_sleeping(),
                "{name} on {ground} is awake: {}",
                velocity(&world, body)
            );
            let found = position(&world, body);
            assert!(
                (found.y - height).abs() < 5.0e-3,
                "{name} on {ground}: {found}, wanted height {height}"
            );
            assert!(
                (found.x - 0.13).hypot(found.z - 0.21) < 0.02,
                "{name} on {ground} wandered to {found}"
            );
        }
    }
}

#[test]
fn nothing_catches_on_the_edges_between_triangles() {
    for (ground, surface) in grounds() {
        for (name, shape, height) in shapes() {
            let mut world = world();
            add(&mut world, Body::fixed(), Collider::new(surface.clone()).friction(0.0));
            let start = Body::dynamic()
                .position(Vec3::new(-8.0, height, 0.21))
                .velocity(Vec3::new(5.0, 0.0, 0.7));
            let body = add(&mut world, start, Collider::new(shape).friction(0.0));
            let mut off = 0.0f32;
            for _ in 0..180 {
                world.step(STEP).unwrap();
                off = off.max((position(&world, body).y - height).abs());
            }
            let speed = velocity(&world, body);
            assert!(
                (speed - Vec3::new(5.0, 0.0, 0.7)).length() < 0.05,
                "{name} on {ground}: {speed}"
            );
            assert!(off < 5.0e-3, "{name} on {ground} moved {off} m up or down");
        }
    }
}

#[test]
fn a_ball_rolls_through_a_valley_of_heights() {
    // z² / 8 along Z, the same along X.
    let line = |row: usize| (row as f32 - 40.0) * 0.1;
    let heights: Vec<f32> = (0..81 * 5).map(|at| line(at / 5).powi(2) / 8.0).collect();
    let mut world = world();
    add(
        &mut world,
        Body::fixed(),
        Collider::new(Shape::height_field(81, &heights, [4.0, 8.0]).unwrap()),
    );
    let body = add(&mut world, at(0.5, 1.31 + 0.1, 3.0), ball(0.1));
    let mut lowest = f32::INFINITY;
    for _ in 0..240 {
        world.step(STEP).unwrap();
        lowest = lowest.min(position(&world, body).z);
        let place = position(&world, body);
        assert!(place.y > place.z.powi(2) / 8.0 + 0.09, "it fell through at {place}");
    }
    assert!(lowest < -2.5, "it only came to {lowest}");
}

#[test]
fn mass_and_inertia_are_those_of_the_shape() {
    let mut world = world();
    let body = add(&mut world, Body::dynamic(), cuboid(0.5, 1.0, 1.5).density(2.0));
    let state = world.body(body).unwrap();
    close(state.mass(), 12.0, 1.0e-4);
    close(state.inertia().x_axis.x, 12.0 / 12.0 * (4.0 + 9.0), 1.0e-3);
    // Two balls on a stick turn like two points and two balls.
    let pair = world.add_body(Body::dynamic()).unwrap();
    for x in [1.0, 4.0] {
        world
            .add_collider(pair, ball(0.5).pose(Pose::from_translation(Vec3::new(x, 0.0, 0.0))))
            .unwrap();
    }
    let state = world.body(pair).unwrap();
    close(state.center_of_mass().x, 2.5, 1.0e-5);
    let one = 1000.0 * 4.0 / 3.0 * std::f32::consts::PI * 0.125;
    close(state.mass(), 2.0 * one, 0.1);
    close(state.inertia().y_axis.y, 2.0 * one * (0.4 * 0.25 + 2.25), 0.5);
}

#[test]
fn shapes_without_a_volume_are_refused() {
    assert!(Shape::ball(0.0).is_err());
    assert!(Shape::cuboid(Vec3::new(1.0, f32::NAN, 1.0)).is_err());
    let flat: Vec<Vec3> = (0..6).map(|k| Vec3::new(k as f32, (k * k) as f32, 0.0)).collect();
    assert!(Shape::convex_hull(&flat).is_err());
    assert!(Shape::mesh(vec![Vec3::ZERO; 3], vec![[0, 1, 3]]).is_err());
    assert!(Shape::height_field(2, &[0.0; 5], [1.0, 1.0]).is_err());
    let mut world = world();
    let body = world.add_body(Body::dynamic()).unwrap();
    assert!(world.add_collider(body, Collider::new(grid(2, 1.0))).is_err());
}
