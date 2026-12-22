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

/// A surface over a grid of squares, `size` wide each, around the origin.
fn surface(cells: u32, size: f32, height: impl Fn(f32, f32) -> f32) -> Shape {
    let place = |at: u32| size * (at as f32 - 0.5 * cells as f32);
    let side = cells + 1;
    let vertices = (0..side * side)
        .map(|at| (place(at / side), place(at % side)))
        .map(|(x, z)| Vec3::new(x, height(x, z), z))
        .collect();
    let squares = (0..cells * cells).map(|at| at / cells * side + at % cells);
    let triangles =
        squares.flat_map(|a| [[a, a + 1, a + side], [a + 1, a + side + 1, a + side]]).collect();
    Shape::mesh(vertices, triangles).unwrap()
}

#[test]
fn meshes_stop_bodies_at_their_rims_and_from_below() {
    let run = |body: Body, shape: Collider| {
        let mut world = floating();
        add(&mut world, Body::fixed(), Collider::new(surface(4, 0.5, |_, _| 0.0)));
        let body = add(&mut world, body, shape);
        for _ in 0..60 {
            world.step(STEP).unwrap();
        }
        position(&world, body)
    };
    for z in [0.0, 0.1, 0.25] {
        for shape in [ball(0.2), cuboid(0.2, 0.2, 0.2)] {
            let from_side = at(2.0, 0.0, z).velocity(Vec3::new(-3.0, 0.0, 0.0));
            let x = run(from_side, shape.clone()).x;
            assert!((1.19..1.7).contains(&x), "{z}: it got to {x}");
            let from_below = at(z, -1.0, z).velocity(Vec3::new(0.0, 3.0, 0.0));
            let y = run(from_below, shape).y;
            assert!((-0.7..-0.19).contains(&y), "{z}: it got to {y}");
        }
    }
}

#[test]
fn nothing_trips_over_the_seams_of_a_mesh() {
    slide_over_seams(true);
    slide_over_seams(false);
}

fn slide_over_seams(ground_first: bool) {
    let mut world = make(Settings { sleep: None, ..Settings::default() });
    let flat = Collider::new(surface(40, 0.61, |_, _| 0.0)).friction(0.0);
    if ground_first {
        add(&mut world, Body::fixed(), flat.clone());
    }
    let velocity = Vec3::new(5.0, 0.0, 0.7);
    let shapes = [
        ball(0.3),
        cuboid(0.3, 0.3, 0.3),
        cuboid(0.9, 0.3, 0.2),
        Collider::new(Shape::capsule(0.4, 0.3).unwrap()),
        Collider::new(Shape::cylinder(0.3, 0.4).unwrap()),
    ];
    let sliders: Vec<_> = (0..)
        .zip(shapes)
        .map(|(k, shape)| {
            let turn = if k == 3 { Quat::from_rotation_x(1.5707964) } else { Quat::IDENTITY };
            let body = at(-11.0, 0.3, 2.0 * k as f32 - 5.0).rotation(turn).velocity(velocity);
            add(&mut world, body, shape.friction(0.0))
        })
        .collect();
    if !ground_first {
        add(&mut world, Body::fixed(), flat);
    }
    for _ in 0..240 {
        world.step(STEP).unwrap();
        for (k, &body) in sliders.iter().enumerate() {
            let state = world.body(body).unwrap();
            assert!(state.velocity().distance(velocity) < 0.01, "{k}: {}", state.velocity());
            assert!(state.spin().length() < 0.02, "{k}: {}", state.spin());
            close(state.pose().translation.y, 0.3, 0.003);
        }
    }
}

#[test]
fn a_box_rests_on_the_tips_of_cones() {
    let cases = [(3u32, 0.0), (3, 0.5), (6, 0.5), (24, 0.0), (24, 0.4)];
    // The triangles can face either way, and either body can come first.
    let ways = [(false, false), (false, true), (true, false), (true, true)];
    for ((sides, lean), (flipped, last)) in
        cases.into_iter().flat_map(|case| ways.map(|way| (case, way)))
    {
        let mut world = world();
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        for (x, z) in [(0.55f32, 0.5), (0.55, -0.5), (-0.55, 0.5), (-0.55, -0.5)] {
            let tip = vertices.len() as u32;
            vertices.push(Vec3::new(x, 1.0, z));
            for k in 0..sides {
                let angle = (k as f32 + 0.3) * std::f32::consts::TAU / sides as f32;
                let foot = x - lean * x.signum() + 0.2 * angle.cos();
                vertices.push(Vec3::new(foot, 0.0, z + 0.2 * angle.sin()));
                let (a, b) = (tip + 1 + (k + 1) % sides, tip + 1 + k);
                triangles.push(if flipped { [tip, b, a] } else { [tip, a, b] });
            }
        }
        let cones = Collider::new(Shape::mesh(vertices, triangles).unwrap());
        let falling = (at(0.0, 1.3, 0.0), cuboid(0.75, 0.2, 0.75));
        let body = if last {
            let body = add(&mut world, falling.0, falling.1);
            add(&mut world, Body::fixed(), cones);
            body
        } else {
            add(&mut world, Body::fixed(), cones);
            add(&mut world, falling.0, falling.1)
        };
        for _ in 0..180 {
            world.step(STEP).unwrap();
        }
        close(position(&world, body).y, 1.2, 0.004);
        assert!(
            world.body(body).unwrap().is_sleeping(),
            "{sides} sides, {lean}, {flipped}, {last}"
        );
    }
}

#[test]
fn balls_roll_over_a_row_of_corners() {
    for speed in [2.0, 20.0, 60.0] {
        let mut world = make(Settings { sleep: None, ..Settings::default() });
        add(&mut world, Body::fixed(), Collider::new(surface(160, 2.0, |_, _| 0.0)));
        let body = at(-155.0, 0.3, 0.0).velocity(Vec3::new(speed, 0.0, 0.0)).spin(Vec3::new(
            0.0,
            0.0,
            -speed / 0.3,
        ));
        let ball = add(&mut world, body, ball(0.3));
        for _ in 0..300 {
            world.step(STEP).unwrap();
            close(position(&world, ball).y, 0.3, 5.0e-5);
        }
        let end = world.body(ball).unwrap().velocity();
        close(end.x / speed, 1.0, 1.0e-4);
        close(end.z / speed, 0.0, 1.0e-4);
    }
}

#[test]
fn scaled_shapes_weigh_what_they_fill() {
    let mass = |shape: Shape| {
        let mut world = floating();
        let body = add(&mut world, Body::dynamic(), Collider::new(shape).density(1.0));
        world.body(body).unwrap().mass()
    };
    let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE];
    let part = Shape::cuboid(Vec3::splat(0.2)).unwrap();
    let parts = [(Pose::from_translation(Vec3::X), part.clone()), (Pose::IDENTITY, part)];
    let shapes = [
        (Shape::ball(0.5).unwrap(), 1.0e-3),
        (Shape::capsule(0.3, 0.2).unwrap(), 1.0e-3),
        (Shape::cuboid(Vec3::new(0.1, 0.2, 0.3)).unwrap(), 1.0e-5),
        (Shape::cylinder(0.3, 0.2).unwrap(), 1.0e-3),
        (Shape::cone(0.3, 0.2).unwrap(), 1.0e-3),
        (Shape::convex_hull(&points).unwrap(), 1.0e-4),
        (Shape::compound(&parts).unwrap(), 1.0e-5),
    ];
    for (shape, within) in shapes {
        for scale in [Vec3::splat(2.0), Vec3::new(1.0, 2.0, 3.0)] {
            let ratio = mass(shape.scaled(scale).unwrap()) / mass(shape.clone());
            let wanted = scale.x * scale.y * scale.z;
            assert!((ratio / wanted - 1.0).abs() < within, "{shape:?} by {scale}: {ratio}");
        }
    }
    let field = Shape::height_field(2, &[1.0, 1.0, 2.0, 2.0], [4.0, 4.0]).unwrap();
    let mut world = world();
    let hill = field.scaled(Vec3::new(2.0, 3.0, 2.0)).unwrap();
    add(&mut world, Body::fixed(), Collider::new(hill));
    let hit = world.cast_ray(Vec3::Y * 9.0, Vec3::NEG_Y, 9.0, &QueryFilter::default());
    close(hit.unwrap().unwrap().point.y, 4.5, 1.0e-3);
    assert!(Shape::ball(1.0).unwrap().scaled(Vec3::new(1.0, 0.0, 1.0)).is_err());
}
