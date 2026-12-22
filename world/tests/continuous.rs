//! Nothing fast passes through anything thin.
mod common;
use common::*;

/// Shoot a body along X at a target and return where it ends up.
fn shoot(world: &mut World, body: Body, collider: Collider, seconds: f32) -> Vec3 {
    let body = add(world, body, collider);
    run(world, seconds);
    position(world, body)
}

fn thin_wall(world: &mut World) {
    add(world, Body::fixed().position(Vec3::new(5.0, 0.0, 0.0)), cuboid(0.002, 5.0, 5.0));
}

#[test]
fn bullets_stop_at_a_thin_wall() {
    // At many offsets, so that some steps end just before the wall.
    for k in 0..40 {
        for (shape, size) in [
            (ball(0.02), 0.02),
            (cuboid(0.03, 0.02, 0.02), 0.03),
            (Collider::new(Shape::capsule(0.05, 0.01).unwrap()), 0.01),
        ] {
            let mut world = floating();
            thin_wall(&mut world);
            let speed = 100.0 + 37.0 * k as f32;
            let bullet = add(
                &mut world,
                at(0.013 * k as f32, 0.0, 0.0).velocity(Vec3::new(speed, 0.0, 0.0)),
                shape,
            );
            let start = momentum_and_energy(&world, bullet).1;
            run(&mut world, 0.5);
            let end = position(&world, bullet);
            assert!(end.x < 5.0, "{speed} m/s, size {size}: ended at {end}");
            // Without restitution the wall takes nearly all of its energy.
            let left = momentum_and_energy(&world, bullet).1 / start;
            assert!(left < 0.02, "{speed} m/s, size {size}: {left} of the energy is left");
        }
    }
}

#[test]
fn without_the_sweep_bullets_pass() {
    let mut world = floating();
    thin_wall(&mut world);
    let body = at(0.0, 0.0, 0.0).velocity(Vec3::new(400.0, 0.0, 0.0)).continuous(false);
    assert!(shoot(&mut world, body, ball(0.02), 0.5).x > 6.0);
}

#[test]
fn a_mesh_stops_bullets_from_both_sides() {
    let corner = |x: f32, y: f32| Vec3::new(0.0, x, y);
    let sheet = || {
        let corners =
            vec![corner(-5.0, -5.0), corner(5.0, -5.0), corner(5.0, 5.0), corner(-5.0, 5.0)];
        Collider::new(Shape::mesh(corners, vec![[0, 1, 2], [0, 2, 3]]).unwrap())
    };
    for sign in [-1.0, 1.0] {
        for k in 0..20 {
            let mut world = floating();
            add(&mut world, Body::fixed(), sheet());
            let start = Vec3::new(-sign * (3.0 + 0.017 * k as f32), 0.3, 0.1 * k as f32 - 1.0);
            let body = Body::dynamic().position(start).velocity(Vec3::new(sign * 300.0, 0.0, 0.0));
            let end = shoot(&mut world, body, cuboid(0.05, 0.05, 0.05), 0.3);
            assert!(end.x * sign < 0.0, "it passed to {end}");
        }
    }
}

#[test]
fn two_bullets_hit_each_other() {
    for k in 0..30 {
        let mut world = floating();
        let a = add(
            &mut world,
            at(-4.0 - 0.031 * k as f32, 0.0, 0.0).velocity(Vec3::new(300.0, 0.0, 0.0)),
            ball(0.05),
        );
        let b =
            add(&mut world, at(4.0, 0.0, 0.0).velocity(Vec3::new(-250.0, 0.0, 0.0)), ball(0.05));
        run(&mut world, 0.3);
        assert!(position(&world, a).x < position(&world, b).x);
        // Head-on without a bounce they go on together.
        close(velocity(&world, a).x, 25.0, 2.0);
        close(velocity(&world, b).x, 25.0, 2.0);
    }
}

#[test]
fn a_bullet_pushes_a_thin_plate_that_moves() {
    let mut world = floating();
    let plate = add(
        &mut world,
        at(5.0, 0.0, 0.0).velocity(Vec3::new(-20.0, 0.0, 0.0)).mass(1.0),
        cuboid(0.005, 1.0, 1.0),
    );
    let bullet = add(
        &mut world,
        at(0.0, 0.0, 0.0).velocity(Vec3::new(400.0, 0.0, 0.0)).mass(0.1),
        ball(0.02),
    );
    run(&mut world, 0.5);
    assert!(position(&world, bullet).x < position(&world, plate).x);
    close(velocity(&world, plate).x, (0.1 * 400.0 - 20.0) / 1.1, 1.0);
}

#[test]
fn a_kinematic_blade_does_not_pass_through_a_ball() {
    let mut world = floating();
    let blade = add(
        &mut world,
        Body::kinematic().position(Vec3::new(-3.0, 0.0, 0.0)).velocity(Vec3::new(150.0, 0.0, 0.0)),
        cuboid(0.01, 1.0, 1.0),
    );
    let body = add(&mut world, at(0.4, 0.0, 0.0).velocity(Vec3::new(-30.0, 0.0, 0.0)), ball(0.1));
    run(&mut world, 0.5);
    assert!(position(&world, body).x > position(&world, blade).x, "{}", position(&world, body));
}

#[test]
fn a_spinning_rod_hits_a_post() {
    // The center passes the post, only the turning ends can reach it.
    for k in 0..96 {
        let mut world = floating();
        add(&mut world, Body::fixed().position(Vec3::new(0.0, 0.8, 0.0)), cuboid(0.01, 0.01, 1.0));
        let body = Body::dynamic()
            .rotation(Quat::from_rotation_z(0.26 * k as f32 + 0.13))
            .spin(Vec3::new(0.0, 0.0, 100.0));
        let width = [0.002, 0.01, 0.03, 0.1][k % 4];
        let rod = add(&mut world, body, cuboid(1.0, width, width));
        let start = momentum_and_energy(&world, rod).1;
        for step in 0..60 {
            world.step(STEP).unwrap();
            let now = momentum_and_energy(&world, rod).1;
            assert!(
                now < 1.02 * start,
                "start {k}, step {step}: a hit raised the energy {} times",
                now / start
            );
        }
        // It may whirl about its length.
        let state = world.body(rod).unwrap();
        let spin = state.spin().reject_from_normalized(state.pose().rotation * Vec3::X).length();
        assert!(spin < 60.0, "start {k}: it still turns at {spin} rad/s");
    }
}

#[test]
fn a_rod_that_whirls_and_tumbles_gains_no_energy_from_a_post() {
    // Turning at all angles to its length it whirls about it. Put back to where
    // it hit the post, it would turn a hundred times as hard with the same spin.
    let mut spun = 0;
    for k in 0..200 {
        let mut world = floating();
        add(&mut world, Body::fixed().position(Vec3::new(0.0, 0.8, 0.0)), cuboid(0.01, 0.01, 1.0));
        let k = k as f32;
        let tilt = Quat::from_rotation_y(0.4 * (0.77 * k).sin()) * Quat::from_rotation_x(k);
        let body = Body::dynamic()
            .rotation(Quat::from_rotation_z(1.7 * k) * tilt)
            .spin(Vec3::new(0.0, 0.0, 100.0));
        let rod = add(&mut world, body, cuboid(1.0, 0.03, 0.03));
        let start = momentum_and_energy(&world, rod).1;
        for step in 0..10 {
            world.step(STEP).unwrap();
            let now = momentum_and_energy(&world, rod).1;
            assert!(now < 1.05 * start, "start {k}, step {step}: {} times the energy", now / start);
        }
        spun += usize::from(velocity(&world, rod).length() > 1.0);
    }
    assert!(spun > 190, "only {spun} hit the post");
}

#[test]
fn a_thrown_rod_that_bounces_about_never_gets_through_a_wall() {
    // It hits with one end, whirls, and hits again while it still touches.
    for k in 0..300 {
        let mut world = floating();
        add(&mut world, Body::fixed(), cuboid(0.005, 9.0, 9.0));
        let k = k as f32;
        let body = at(-1.37 - 0.013 * k, 0.0, 0.0)
            .velocity(Vec3::new(400.0 - k, 0.0, 0.0))
            .rotation(Quat::from_rotation_z(k) * Quat::from_rotation_y(0.3 * k))
            .spin(Vec3::new(3.0, 5.0, 40.0));
        let rod = add(&mut world, body, cuboid(0.02, 0.4, 0.02));
        for step in 0..30 {
            world.step(STEP).unwrap();
            let place = position(&world, rod);
            assert!(place.x < 0.0, "start {k}, step {step}: it got to {place}");
        }
    }
}

#[test]
fn a_fast_box_slides_over_the_ground_unhindered() {
    let mut world = world();
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    for x in 0..61u32 {
        for z in 0..3u32 {
            corners.push(Vec3::new(2.0 * x as f32 - 5.0, 0.0, 4.0 * z as f32 - 4.0));
            if x < 60 && z < 2 {
                let at = 3 * x + z;
                triangles.extend([[at, at + 1, at + 3], [at + 1, at + 4, at + 3]]);
            }
        }
    }
    add(
        &mut world,
        Body::fixed(),
        Collider::new(Shape::mesh(corners, triangles).unwrap()).friction(0.0),
    );
    let body = add(
        &mut world,
        at(0.0, 0.1, 0.0).velocity(Vec3::new(60.0, 0.0, 0.0)),
        cuboid(0.1, 0.1, 0.1).friction(0.0),
    );
    let mut highest = 0.0f32;
    for _ in 0..90 {
        world.step(STEP).unwrap();
        highest = highest.max((position(&world, body).y - 0.1).abs());
    }
    close(position(&world, body).x, 90.0, 0.1);
    assert!(highest < 2.0e-3, "it left the ground by {highest} m");
}

#[test]
fn a_fast_body_notices_the_trigger_it_crosses() {
    let mut world = floating();
    let gate = add(
        &mut world,
        Body::fixed().position(Vec3::new(3.3, 0.0, 0.0)),
        cuboid(0.01, 1.0, 1.0).sensor(true),
    );
    let sensor = world.body(gate).unwrap().colliders().next().unwrap();
    add(&mut world, at(0.0, 0.0, 0.0).velocity(Vec3::new(300.0, 0.0, 0.0)), ball(0.02));
    let mut heard = Vec::new();
    for _ in 0..10 {
        world.step(STEP).unwrap();
        heard.extend(world.events().iter().map(|event| match event {
            Event::SensorEntered { sensor: name, .. } if *name == sensor => 'e',
            Event::SensorLeft { sensor: name, .. } if *name == sensor => 'l',
            other => panic!("{other:?}"),
        }));
    }
    assert_eq!(heard, ['e', 'l']);
}
