//! Compares motion with what mechanics predicts.
mod common;
use common::*;

#[test]
fn a_falling_body_follows_a_parabola() {
    let mut world = world();
    let body = add(&mut world, at(0.0, 0.0, 0.0).velocity(Vec3::new(3.0, 5.0, 0.0)), ball(0.1));
    run(&mut world, 2.0);
    // Semi-implicit steps of h fall g·t·h/2 further.
    let step = STEP / world.settings().substeps as f32;
    let expected = 5.0 * 2.0 - 0.5 * 9.81 * 4.0 - 0.5 * 9.81 * 2.0 * step;
    close(position(&world, body).x, 6.0, 1.0e-3);
    close(position(&world, body).y, expected, 2.0e-3);
}

#[test]
fn a_box_on_a_slope_slides_only_above_its_friction() {
    for (angle, friction, slides) in [(0.45f32, 0.5, false), (0.48, 0.5, true)] {
        let mut world = world();
        let turn = Quat::from_rotation_z(-angle);
        add(&mut world, Body::fixed().rotation(turn), cuboid(50.0, 0.5, 5.0).friction(friction));
        let start = turn * Vec3::new(0.0, 0.7, 0.0);
        let body = add(
            &mut world,
            Body::dynamic().position(start).rotation(turn),
            cuboid(0.4, 0.2, 0.4).friction(friction),
        );
        run(&mut world, 2.0);
        let moved = position(&world, body).distance(start);
        // tan 0.45 = 0.483, tan 0.48 = 0.521.
        if slides {
            let acceleration = 9.81 * (angle.sin() - friction * angle.cos());
            close(moved, 0.5 * acceleration * 4.0, 0.03);
        } else {
            assert!(moved < 2.0e-3, "it crept {moved} m");
        }
    }
}

#[test]
fn a_sliding_box_stops_after_the_predicted_distance() {
    let mut world = world();
    ground(&mut world);
    let body = add(
        &mut world,
        at(0.0, 0.1, 0.0).velocity(Vec3::new(4.0, 0.0, 0.0)),
        cuboid(0.5, 0.1, 0.5).friction(0.4),
    );
    run(&mut world, 3.0);
    let friction = (0.4f32 * 0.6).sqrt();
    close(position(&world, body).x, 16.0 / (2.0 * friction * 9.81), 0.03);
}

#[test]
fn a_ball_bounces_to_the_height_of_its_restitution() {
    let mut world = world();
    ground(&mut world);
    let body = add(&mut world, at(0.0, 2.2, 0.0), ball(0.2).restitution(0.8));
    let mut highest = 0.0f32;
    let mut landed = false;
    for _ in 0..150 {
        world.step(STEP).unwrap();
        let up = velocity(&world, body).y > 0.0;
        landed |= up;
        if landed && up {
            highest = highest.max(position(&world, body).y);
        }
    }
    close(highest - 0.2, 2.0 * 0.64, 0.08);
}

#[test]
fn a_rolling_ball_turns_as_fast_as_it_moves() {
    let mut world = world();
    ground(&mut world);
    let body = add(&mut world, at(0.0, 0.5, 0.0).velocity(Vec3::new(7.0, 0.0, 0.0)), ball(0.5));
    run(&mut world, 2.0);
    // A solid ball keeps 5/7 of its speed once it rolls.
    let state = world.body(body).unwrap();
    close(state.velocity().x, 5.0, 0.03);
    close(state.spin().z, -10.0, 0.06);
    close(state.pose().translation.y, 0.5, 2.0e-3);
}

#[test]
fn collisions_keep_momentum() {
    let mut world = floating();
    let mut bodies = Vec::new();
    for k in 0..40 {
        let place = Vec3::new((k % 4) as f32, (k / 4 % 4) as f32, (k / 16) as f32) * 0.9;
        let velocity = 3.0 * (Vec3::splat(1.2) - place) + Vec3::new(0.3, 0.1, 0.0);
        let spin = Vec3::new(k as f32 * 0.1, 1.0, -0.5);
        let shape = if k % 2 == 0 { cuboid(0.2, 0.15, 0.3) } else { ball(0.25) };
        bodies.push(add(
            &mut world,
            Body::dynamic().position(place).velocity(velocity).spin(spin),
            shape.restitution(0.3).events(true),
        ));
    }
    let momentum = |world: &World| {
        let mut sum = (Vec3::ZERO, Vec3::ZERO, 0.0);
        for &body in &bodies {
            let state = world.body(body).unwrap();
            let turn = Mat3::from_quat(state.pose().rotation);
            let push = state.mass() * state.velocity();
            let inertia = turn * state.inertia() * turn.transpose();
            sum.0 += push;
            sum.1 += state.center_of_mass().cross(push) + inertia * state.spin();
            sum.2 += push.length();
        }
        sum
    };
    let before = momentum(&world);
    let mut touched = 0;
    for _ in 0..90 {
        world.step(STEP).unwrap();
        touched += world.contacts().count();
    }
    let after = momentum(&world);
    assert!(touched > 50, "only {touched} contacts");
    assert!((after.0 - before.0).length() < 1.0e-3 * before.2, "{:?} {:?}", before, after);
    assert!((after.1 - before.1).length() < 2.0e-2 * before.2, "{:?} {:?}", before, after);
}

#[test]
fn a_tumbling_body_keeps_its_angular_momentum_and_energy() {
    let mut world = floating();
    // Turning about the middle axis is unstable, so that it tumbles.
    let body =
        add(&mut world, at(0.0, 0.0, 0.0).spin(Vec3::new(0.01, 8.0, 0.0)), cuboid(0.1, 0.2, 0.4));
    let measure = |world: &World| {
        let state = world.body(body).unwrap();
        let turn = Mat3::from_quat(state.pose().rotation);
        let momentum = turn * state.inertia() * turn.transpose() * state.spin();
        (momentum, 0.5 * momentum.dot(state.spin()))
    };
    let (momentum, energy) = measure(&world);
    let mut lowest = f32::INFINITY;
    for _ in 0..1200 {
        world.step(STEP).unwrap();
        let state = world.body(body).unwrap();
        // Seen from the body: in the world its momentum keeps pointing up.
        lowest = lowest.min((state.pose().rotation.inverse() * state.spin()).y);
        let now = measure(&world);
        let drift = (now.0 - momentum).length() / momentum.length();
        // A GPU has only single precision.
        assert!(drift < if on_gpu() { 3.0e-3 } else { 1.0e-3 }, "{drift}");
        close(now.1 / energy, 1.0, 0.02);
    }
    assert!(lowest < -5.0, "it never flipped");
}

#[test]
fn a_resting_body_presses_with_its_weight() {
    let mut world = make(Settings { sleep: None, ..Settings::default() });
    ground(&mut world);
    let body = add(&mut world, at(0.0, 0.2, 0.0), cuboid(0.2, 0.2, 0.2).events(true));
    run(&mut world, 2.0);
    let weight = world.body(body).unwrap().mass() * 9.81;
    let push: f32 = world.contacts().map(|contact| contact.impulse).sum();
    close(push / (weight * STEP), 1.0, 1.0e-2);
}

#[test]
fn locked_axes_hold() {
    let mut world = world();
    ground(&mut world);
    let character = Body::dynamic()
        .position(Vec3::new(0.0, 1.0, 0.0))
        .lock_turning([true, false, true])
        .lock_movement([false, false, true]);
    let body = add(&mut world, character, cuboid(0.2, 0.9, 0.3));
    for k in 0..60 {
        add(
            &mut world,
            at(-3.0 - k as f32, 1.5, 0.1).velocity(Vec3::new(9.0, 1.0, 0.0)),
            ball(0.2),
        );
    }
    run(&mut world, 4.0);
    let state = world.body(body).unwrap();
    let up = state.pose().rotation * Vec3::Y;
    close(up.y, 1.0, 1.0e-5);
    close(state.pose().translation.z, 0.0, 1.0e-5);
    assert!(state.pose().translation.x > 0.1 && state.spin().y != 0.0);
}

#[test]
fn a_moving_platform_carries_its_load() {
    let mut world = world();
    let platform = add(&mut world, Body::kinematic(), cuboid(2.0, 0.1, 2.0));
    let body = add(&mut world, at(0.5, 0.3, 0.0), cuboid(0.2, 0.2, 0.2));
    for k in 1..=300 {
        let angle = k as f32 * STEP * 0.5;
        let pose = Pose::from_parts(
            Vec3::new(0.0, (angle * 2.0).sin(), 0.0),
            Quat::from_rotation_y(angle),
        );
        world.move_to(platform, pose, STEP).unwrap();
        world.step(STEP).unwrap();
        assert!((position(&world, platform) - pose.translation).length() < 1.0e-4);
    }
    let pose = world.body(platform).unwrap().pose();
    let on_platform = pose.inverse_transform_point(position(&world, body));
    close(on_platform.x, 0.5, 0.05);
    close(on_platform.z, 0.0, 0.05);
    close(on_platform.y, 0.3, 0.01);
}

/// Every bit of the state of a world.
fn fingerprint(world: &World) -> Vec<u32> {
    let mut bits = Vec::new();
    for (_, body) in world.bodies() {
        let pose = body.pose();
        for value in pose.translation.to_array().into_iter().chain(pose.rotation.to_array()) {
            bits.push(value.to_bits());
        }
        for value in body.velocity().to_array().into_iter().chain(body.spin().to_array()) {
            bits.push(value.to_bits());
        }
    }
    bits
}

#[test]
fn the_number_of_threads_does_not_change_the_result() {
    let result = |threads: usize| {
        let mut world = make(Settings { threads, ..Settings::default() });
        ground(&mut world);
        let mut last = None;
        for k in 0..600 {
            let place = Vec3::new(
                (k % 10) as f32 * 0.45,
                0.3 + (k / 100) as f32 * 0.5,
                (k / 10 % 10) as f32 * 0.45,
            );
            let shape = if k % 3 == 0 { ball(0.2) } else { cuboid(0.2, 0.2, 0.2) };
            let body = add(
                &mut world,
                Body::dynamic().position(place).velocity(Vec3::new(0.0, -20.0, 1.0)),
                shape.events(k % 7 == 0),
            );
            if k % 5 == 4 {
                let frames = [
                    Pose::from_translation(Vec3::new(0.25, 0.0, 0.0)),
                    Pose::from_translation(Vec3::new(-0.25, 0.0, 0.0)),
                ];
                world
                    .add_joint(Joint::new(
                        JointKind::Ball { swing: None, twist: None, spring: None },
                        [last.unwrap(), body],
                        frames,
                    ))
                    .unwrap();
            }
            last = Some(body);
        }
        let mut events = Vec::new();
        for _ in 0..120 {
            world.step(STEP).unwrap();
            events.extend_from_slice(world.events());
        }
        (fingerprint(&world), events)
    };
    let alone = result(1);
    assert!(!alone.1.is_empty());
    for threads in [2, 5, 12] {
        assert!(result(threads) == alone, "{threads} threads differ");
    }
}

#[test]
fn thin_bodies_keep_their_energy_while_they_tumble() {
    for (size, spin) in [
        (Vec3::new(1.0, 0.01, 0.01), Vec3::new(20.0, 30.0, 60.0)),
        (Vec3::new(1.0, 0.05, 0.06), Vec3::new(30.0, 0.0, 80.0)),
        (Vec3::new(1.0, 0.05, 0.06), Vec3::new(300.0, 40.0, 80.0)),
        (Vec3::new(0.5, 0.02, 0.5), Vec3::new(20.0, 60.0, 1.0)),
        (Vec3::new(0.1, 0.2, 0.4), Vec3::new(3.0, 60.0, 1.0)),
    ] {
        let mut world = floating();
        let body = add(&mut world, at(0.0, 0.0, 0.0).spin(spin), cuboid(size.x, size.y, size.z));
        let start = momentum_and_energy(&world, body);
        // A minute, since errors add up.
        for _ in 0..3600 {
            world.step(STEP).unwrap();
            let now = momentum_and_energy(&world, body);
            // A GPU has only single precision.
            let limit = if on_gpu() { 2.0e-2 } else { 2.0e-3 };
            close((now.0 - start.0).length() / start.0.length(), 0.0, limit);
            close(now.1 / start.1, 1.0, if on_gpu() { 2.0e-2 } else { 5.0e-3 });
        }
    }
}

#[test]
fn wheels_roll_straight_at_any_speed() {
    let on_its_side = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let mut corners = Vec::new();
    let mut triangles = Vec::new();
    for x in 0..161u32 {
        for z in 0..3u32 {
            corners.push(Vec3::new(2.0 * x as f32 - 5.0, 0.0, 4.0 * z as f32 - 4.0));
            if x < 160 && z < 2 {
                let at = 3 * x + z;
                triangles.extend([[at, at + 1, at + 3], [at + 1, at + 4, at + 3]]);
            }
        }
    }
    // Nothing holds the heading of a free wheel, so that tiny errors add up,
    // most of all where triangles meet.
    let grounds = [
        ("half-space", Shape::half_space(Vec3::Y).unwrap(), 0.0, 2.0),
        ("box", Shape::cuboid(Vec3::new(400.0, 1.0, 5.0)).unwrap(), -1.0, 2.0),
        ("mesh", Shape::mesh(corners, triangles).unwrap(), 0.0, 5.0),
    ];
    let shapes = [
        ("cylinder", Shape::cylinder(0.1, 0.3).unwrap()),
        ("capsule", Shape::capsule(0.2, 0.3).unwrap()),
        ("ball", Shape::ball(0.3).unwrap()),
    ];
    for (ground, floor, height, degrees) in grounds {
        for speed in [2.0, 20.0, 60.0] {
            for (name, shape) in &shapes {
                let what = format!("{name} on {ground} at {speed} m/s");
                let mut world = make(Settings { sleep: None, ..Settings::default() });
                add(
                    &mut world,
                    Body::fixed().position(Vec3::new(0.0, height, 0.0)),
                    Collider::new(floor.clone()),
                );
                let body =
                    at(0.0, 0.3, 0.0).rotation(on_its_side).velocity(Vec3::new(speed, 0.0, 0.0));
                let wheel = add(
                    &mut world,
                    body.spin(Vec3::new(0.0, 0.0, -speed / 0.3)),
                    Collider::new(shape.clone()),
                );
                for _ in 0..300 {
                    world.step(STEP).unwrap();
                    let off = position(&world, wheel).y - 0.3;
                    assert!(off.abs() < 1.0e-3, "{what}: {off} m off the ground");
                }
                let end = velocity(&world, wheel);
                assert!((end.x / speed - 1.0).abs() < 0.005, "{what}: {end}");
                assert!(
                    (end.z / speed).atan().to_degrees().abs() < degrees,
                    "{what} veered: {end}"
                );
            }
        }
    }
}

#[test]
fn damped_rolling_dies_out() {
    let on_its_side = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let corner = |x: f32, z: f32| Vec3::new(x, 0.0, z);
    let corners = vec![corner(-9.0, -9.0), corner(9.0, -9.0), corner(9.0, 9.0), corner(-9.0, 9.0)];
    let grounds = [
        (Shape::mesh(corners, vec![[0, 2, 1], [0, 3, 2]]).unwrap(), 0.0),
        (Shape::cuboid(Vec3::new(9.0, 1.0, 9.0)).unwrap(), -1.0),
    ];
    for (floor, height) in grounds {
        for shape in [
            Shape::cylinder(0.15, 0.2).unwrap(),
            Shape::capsule(0.15, 0.2).unwrap(),
            Shape::cone(0.15, 0.2).unwrap(),
            Shape::ball(0.2).unwrap(),
        ] {
            let mut world = make(Settings { sleep: None, ..Settings::default() });
            add(
                &mut world,
                Body::fixed().position(Vec3::new(0.0, height, 0.0)),
                Collider::new(floor.clone()),
            );
            let body = at(0.0, 0.2, 0.0)
                .rotation(on_its_side)
                .velocity(Vec3::X)
                .spin(Vec3::new(0.0, 0.0, -5.0));
            let body = add(&mut world, body.spin_damping(1.0), Collider::new(shape));
            run(&mut world, 20.0);
            let speed = velocity(&world, body).length();
            assert!(speed < 0.004, "{speed}");
        }
    }
}

#[test]
fn bodies_that_dont_touch_dont_change_each_others_path() {
    let drop = |neighbors: usize| {
        let mut world = world();
        ground(&mut world);
        // Tumbling boxes are solved together with whatever else is near the
        // ground, in groups of four.
        let first = (0..neighbors).map(|k| {
            let place = at(3.0 * (k + 1) as f32, 0.45, 0.0).spin(Vec3::new(9.0, 5.0, 7.0));
            (place, cuboid(0.4, 0.2, 0.1))
        });
        for (body, collider) in first.collect::<Vec<_>>() {
            add(&mut world, body, collider);
        }
        let place = at(0.0, 1.0, 0.0).velocity(Vec3::new(1.0, 0.0, 0.5));
        let ball = add(&mut world, place, ball(0.25).restitution(0.5));
        let steps = 0..90;
        steps
            .map(|_| {
                world.step(STEP).unwrap();
                (position(&world, ball), velocity(&world, ball))
            })
            .collect::<Vec<_>>()
    };
    let alone = drop(0);
    for neighbors in 1..=3 {
        for (step, (found, wanted)) in drop(neighbors).iter().zip(&alone).enumerate() {
            assert_eq!(found, wanted, "step {step} with {neighbors} neighbors");
        }
    }
}

#[test]
fn a_body_can_be_edited_while_it_moves() {
    let mut world = floating();
    let start = at(0.0, 0.0, 0.0).velocity(Vec3::X).spin(Vec3::Y);
    let body = add(&mut world, start, ball(0.5));
    run(&mut world, 0.5);
    let edit = |body: &mut Body| {
        // The pose and the velocity are not for this.
        *body = body.clone().damping(1.0).lock_turning([false, true, false]).mass(3.0);
        body.pose = Pose::from_translation(Vec3::splat(9.0));
        body.velocity = Vec3::ZERO;
    };
    world.edit_body(body, edit).unwrap();
    let state = world.body(body).unwrap();
    close(state.pose().translation.x, 0.5, 1.0e-3);
    close(state.mass(), 3.0, 1.0e-5);
    run(&mut world, 1.0);
    // It fades with e to the minus time.
    close(velocity(&world, body).x, (-1.0f32).exp(), 0.01);
    assert!(world.body(body).unwrap().spin().y == 1.0 || world.body(body).unwrap().spin().y == 0.0);
    assert!(world.edit_body(body, |body| body.damping = -1.0).is_err());
    world.edit_body(body, |body| body.kind = BodyKind::Fixed).unwrap();
    assert_eq!(velocity(&world, body), Vec3::ZERO);
}
