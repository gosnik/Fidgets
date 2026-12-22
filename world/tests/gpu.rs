//! The world on the GPU. Needs one that can compute.
#![cfg(feature = "gpu")]

mod common;
use common::*;
use fidgets::gpu::{Capacity, GpuBody, GpuEvent, GpuWorld, Pipelines, State, request_device};
use std::sync::{Arc, LazyLock};

static GPU: LazyLock<(wgpu::Device, wgpu::Queue, Arc<Pipelines>)> = LazyLock::new(|| {
    let (device, queue) = pollster::block_on(request_device()).unwrap();
    let pipelines = Arc::new(Pipelines::new(&device));
    (device, queue, pipelines)
});

fn with(settings: Settings, bodies: u32) -> GpuWorld {
    let (device, queue, pipelines) = &*GPU;
    GpuWorld::new(device, queue, pipelines, settings, Capacity::bodies(bodies)).unwrap()
}

fn gpu(bodies: u32) -> GpuWorld {
    with(Settings::default(), bodies)
}

fn weightless(bodies: u32) -> GpuWorld {
    with(Settings { gravity: Vec3::ZERO, ..Settings::default() }, bodies)
}

fn floor(world: &mut GpuWorld) -> GpuBody {
    world.add(Body::fixed().position(Vec3::new(0.0, -0.5, 0.0)), cuboid(50.0, 0.5, 50.0)).unwrap()
}

/// Step for some time and check that nothing was left out.
fn go(world: &mut GpuWorld, seconds: f32) -> Vec<State> {
    let steps = (seconds / STEP).round() as u32;
    for step in 0..steps {
        world.step(STEP).unwrap();
        if step % 16 == 15 {
            check(world);
        }
    }
    check(world);
    world.read_states()
}

fn check(world: &mut GpuWorld) {
    world.read_states();
    let status = *world.status().0;
    let lost = [status.lost_neighbors, status.lost_pairs, status.lost_contacts, status.broken];
    assert_eq!(lost, [0; 4], "{status:?}");
}

fn place(state: &State) -> Vec3 {
    Vec3::from_array(state.center)
}

fn speed(state: &State) -> Vec3 {
    Vec3::from_slice(&state.velocity)
}

fn spin(state: &State) -> Vec3 {
    Vec3::from_slice(&state.spin)
}

#[test]
fn a_body_falls_like_in_the_cpu_world() {
    let mut world = gpu(4);
    let body = at(1.0, 50.0, 2.0).velocity(Vec3::new(3.0, 1.0, 0.0)).spin(Vec3::new(1.0, 2.0, 3.0));
    let shape = cuboid(0.5, 0.3, 0.1);
    let mut same = common::world();
    let other = add(&mut same, body.clone(), shape.clone());
    world.add(body, shape).unwrap();
    let state = go(&mut world, 2.0)[0];
    run(&mut same, 2.0);
    let found = place(&state);
    // Half a substep early, as velocities change first.
    close(found.y, 50.0 + 2.0 - 0.5 * 9.81 * 4.0, 0.03);
    close(found.x, 7.0, 1.0e-4);
    assert!((found - position(&same, other)).length() < 1.0e-3);
    let turn = same.body(other).unwrap().pose().rotation;
    let dot = turn.dot(Quat::from_array(state.rotation)).abs();
    assert!(2.0 * dot.min(1.0).acos() < 0.01, "turned apart by {}", 2.0 * dot.acos());
}

#[test]
fn every_shape_rests_on_every_ground() {
    let up = Vec3::new(0.2, 1.0, -0.1).normalize();
    let tilt = Quat::from_rotation_arc(Vec3::Y, up);
    let grounds = [
        (Body::fixed(), Collider::new(Shape::half_space(up).unwrap())),
        (Body::fixed().position(-0.5 * up).rotation(tilt), cuboid(30.0, 0.5, 30.0)),
    ];
    for (which, (ground, collider)) in grounds.into_iter().enumerate() {
        let mut world = gpu(8);
        world.add(ground, collider.friction(1.0)).unwrap();
        let lying = tilt * Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let shapes = [
            (cuboid(0.3, 0.2, 0.4), tilt, 0.2),
            (Collider::new(Shape::capsule(0.4, 0.15).unwrap()), lying, 0.15),
            // Upright it rolls away, so that only its height is known.
            (ball(0.25), tilt, 0.25),
        ];
        for (at, (shape, turn, height)) in shapes.iter().enumerate() {
            let side = tilt * Vec3::new(3.0 * at as f32, 0.0, 0.0);
            let body = Body::dynamic().position(side + (height + 0.1) * up).rotation(*turn);
            world.add(body, shape.clone().friction(1.0)).unwrap();
        }
        let states = go(&mut world, 2.0);
        for (state, (_, _, height)) in states[1..].iter().zip(&shapes) {
            close(place(state).dot(up), *height, 2.0e-3);
        }
        for state in &states[1..2] {
            assert!(
                speed(state).length() < 1.0e-3 && spin(state).length() < 1.0e-3,
                "{which}: {state:?}"
            );
        }
    }
}

#[test]
fn hits_keep_momentum() {
    let mut world = weightless(64);
    let shapes =
        [cuboid(0.2, 0.3, 0.25), ball(0.25), Collider::new(Shape::capsule(0.2, 0.15).unwrap())];
    let mut masses = Vec::new();
    for k in 0..60usize {
        let from = Vec3::new((k % 4) as f32, (k / 4 % 4) as f32, (k / 16) as f32) - 1.5;
        let mass = 1.0 + (k % 5) as f32;
        let turn = Vec3::new((k % 3) as f32, (k % 7) as f32 - 3.0, 1.0);
        let body =
            Body::dynamic().position(from).velocity(-2.0 * from + Vec3::X).spin(turn).mass(mass);
        world.add(body, shapes[k % 3].clone().restitution(0.5)).unwrap();
        masses.push(mass);
    }
    let momentum = |states: &[State]| -> (Vec3, Vec3) {
        let sum = states.iter().zip(&masses).map(|(state, &mass)| mass * speed(state)).sum();
        // Without the bodies' own spin, whose share is not needed here.
        (sum, states.iter().zip(&masses).map(|(state, &mass)| mass * place(state)).sum())
    };
    let before = momentum(&world.read_states());
    let states = go(&mut world, 3.0);
    let after = momentum(&states);
    let total: f32 = masses.iter().sum();
    let hits = states.iter().filter(|state| (speed(state) - Vec3::X).length() < 1.0).count();
    assert!(hits > 5, "the bodies hardly met");
    assert!((after.0 - before.0).length() < 1.0e-4 * total, "{before:?} {after:?}");
    let drift = after.1 - before.1 - 3.0 * before.0;
    assert!(drift.length() < 1.0e-3 * total, "the middle moved by {drift} kg m");
}

#[test]
fn stacks_and_pyramids_come_to_rest() {
    // Boxes per column, and how heavy the top one is.
    for (height, load) in [(10, 1.0), (30, 1.0), (4, 50.0)] {
        let mut world = gpu(64);
        floor(&mut world);
        for k in 0..height {
            let mass = if k + 1 == height { load } else { 1.0 };
            world.add(at(0.0, 0.5 + k as f32, 0.0).mass(mass), cuboid(0.5, 0.5, 0.5)).unwrap();
        }
        let states = go(&mut world, 6.0);
        for (k, state) in states[1..].iter().enumerate() {
            let wanted = Vec3::new(0.0, 0.5 + k as f32, 0.0);
            // In the CPU world the stack of 30 boxes gives by 6.1 cm.
            let give = if height == 30 { 0.065 } else { 0.03 };
            assert!(
                (place(state) - wanted).length() < give,
                "{height}/{load}: box {k} at {state:?}"
            );
            assert!(state.is_sleeping(), "{height}/{load}: box {k} is restless: {state:?}");
        }
    }
    let mut world = gpu(256);
    floor(&mut world);
    let mut wanted = Vec::new();
    for row in 0..12 {
        for k in 0..12 - row {
            let place = Vec3::new(1.05 * (k as f32 + 0.5 * row as f32), 0.5 + row as f32, 0.0);
            world.add(Body::dynamic().position(place), cuboid(0.5, 0.5, 0.5)).unwrap();
            wanted.push(place);
        }
    }
    let states = go(&mut world, 6.0);
    for (state, wanted) in states[1..].iter().zip(wanted) {
        assert!((place(state) - wanted).length() < 0.03, "{wanted}: {state:?}");
        assert!(state.is_sleeping(), "restless: {state:?}");
    }
}

#[test]
fn friction_holds_on_slopes_up_to_its_angle() {
    for (friction, slides) in [(0.45, false), (0.35, true)] {
        // A slope of 0.4.
        let angle = 0.4f32.atan();
        let tilt = Quat::from_rotation_z(-angle);
        let mut world = gpu(4);
        let ground = Body::fixed().rotation(tilt).position(tilt * Vec3::new(0.0, -0.5, 0.0));
        world.add(ground, cuboid(50.0, 0.5, 5.0).friction(friction)).unwrap();
        let start = tilt * Vec3::new(0.0, 0.2, 0.0);
        let body = Body::dynamic().position(start).rotation(tilt);
        world.add(body, cuboid(0.3, 0.2, 0.3).friction(friction)).unwrap();
        let state = go(&mut world, 1.0)[1];
        let way = (place(&state) - start).length();
        let pull = 9.81 * (angle.sin() - friction * angle.cos());
        let wanted = if slides { 0.5 * pull } else { 0.0 };
        close(way, wanted, 0.01);
    }
}

#[test]
fn fast_bodies_dont_pass_thin_walls() {
    for speed in [30.0, 120.0, 400.0] {
        let mut world = weightless(16);
        // The wall is 1 cm thick.
        world.add(Body::fixed(), cuboid(0.005, 3.0, 3.0)).unwrap();
        let shapes = [
            ball(0.1),
            cuboid(0.1, 0.05, 0.1),
            Collider::new(Shape::capsule(0.1, 0.05).unwrap()),
            cuboid(0.02, 0.4, 0.02),
        ];
        for (k, shape) in shapes.into_iter().enumerate() {
            let body = at(-1.37, 1.2 * k as f32 - 1.8, 0.1)
                .velocity(Vec3::new(speed, 0.0, 0.0))
                .spin(Vec3::new(3.0, 5.0, 40.0));
            world.add(body, shape).unwrap();
        }
        let states = go(&mut world, 0.5);
        for (k, state) in states[1..].iter().enumerate() {
            assert!(place(state).x < 0.0, "{speed} m/s: body {k} is at {}", place(state));
        }
    }
}

#[test]
fn fast_bodies_hit_small_and_moving_ones() {
    let mut world = weightless(8);
    let bullet =
        world.add(at(-6.0, 0.0, 0.0).velocity(Vec3::new(300.0, 0.0, 0.0)).mass(0.1), ball(0.05));
    let plate = world.add(
        at(0.0, 0.0, 0.0).mass(10.0).velocity(Vec3::new(-20.0, 0.0, 0.0)),
        cuboid(0.01, 0.4, 0.4),
    );
    let [bullet, plate] = [bullet, plate].map(|body| body.unwrap().index as usize);
    let states = go(&mut world, 0.25);
    assert!(place(&states[bullet]).x < place(&states[plate]).x, "it passed");
    // Without a bounce they stay together.
    let together = (0.1 * 300.0 - 10.0 * 20.0) / 10.1;
    close(speed(&states[plate]).x, together, 0.05);
}

#[test]
fn a_heap_settles_without_overlap_and_the_same_every_time() {
    let build = || {
        let mut world = gpu(700);
        floor(&mut world);
        let shapes =
            [cuboid(0.2, 0.3, 0.25), ball(0.25), Collider::new(Shape::capsule(0.2, 0.15).unwrap())];
        let mut added = Vec::new();
        for (side, turn) in [(-3.2, 0.0), (3.2, 0.0), (-3.2, 1.0), (3.2, 1.0)] {
            let (x, z) = if turn == 0.0 { (side, 0.0) } else { (0.0, side) };
            let size = if turn == 0.0 { [0.2, 2.0, 3.4] } else { [3.4, 2.0, 0.2] };
            let wall = Body::fixed().position(Vec3::new(x, 2.0, z));
            world.add(wall, cuboid(size[0], size[1], size[2])).unwrap();
        }
        for k in 0..600usize {
            let place = Vec3::new((k % 8) as f32 - 3.5, 0.0, (k / 8 % 8) as f32 - 3.5) * 0.68;
            let place = place + Vec3::Y * (0.6 + 0.7 * (k / 64) as f32);
            world
                .add(
                    Body::dynamic().position(place).spin(Vec3::new(1.0, 0.3, 0.7)),
                    shapes[k % 3].clone(),
                )
                .unwrap();
            added.push(shapes[k % 3].shape.clone());
        }
        (world, added)
    };
    let (mut world, shapes) = build();
    let states = go(&mut world, 8.0);
    let (mut again, _) = build();
    assert!(go(&mut again, 8.0) == states, "a second run ends differently");
    let bodies: Vec<_> = states[5..]
        .iter()
        .zip(&shapes)
        .map(|(state, shape)| {
            (Pose::from_parts(place(state), Quat::from_array(state.rotation)), shape)
        })
        .collect();
    let mut deepest = 0.0f32;
    for (at, (pose, shape)) in bodies.iter().enumerate() {
        assert!(pose.translation.y > 0.1, "it fell through the floor: {pose:?}");
        for (other_pose, other) in &bodies[at + 1..] {
            let found = parry3d::query::contact(
                pose,
                &**shape.as_parry(),
                other_pose,
                &**other.as_parry(),
                0.0,
            );
            deepest = deepest.min(found.unwrap().map_or(0.0, |found| found.dist));
        }
    }
    assert!(deepest > -0.02, "two bodies overlap by {}", -deepest);
    let moving = states[5..].iter().filter(|state| speed(state).length() > 0.1).count();
    assert!(moving < 12, "{moving} bodies still move");
}

#[test]
fn kinematic_bodies_push_and_removed_ones_dont() {
    let mut world = gpu(8);
    floor(&mut world);
    let pusher =
        Body::kinematic().position(Vec3::new(-2.0, 0.5, 0.0)).velocity(Vec3::new(1.0, 0.0, 0.0));
    let pusher = world.add(pusher, cuboid(0.2, 0.4, 1.0)).unwrap();
    let load = world.add(at(-1.0, 0.25, 0.0), cuboid(0.25, 0.25, 0.25)).unwrap();
    let states = go(&mut world, 3.0);
    close(place(&states[pusher.index as usize]).x, 1.0, 1.0e-3);
    close(place(&states[load.index as usize]).x, 1.45, 0.01);
    world.remove(pusher).unwrap();
    assert_eq!(world.remove(pusher), Err(Error::Stale));
    let before = go(&mut world, 1.0)[load.index as usize];
    world.set_velocity(load, Vec3::new(-3.0, 0.0, 0.0), Vec3::ZERO).unwrap();
    let after = go(&mut world, 1.0)[load.index as usize];
    // Friction stops it: v² / (2 µ g) with a friction of 0.6.
    close(place(&before).x - place(&after).x, 9.0 / (2.0 * 0.6 * 9.81), 0.03);
}

#[test]
fn sleeping_bodies_wake_when_their_support_goes_or_something_comes() {
    let mut world = gpu(16);
    floor(&mut world);
    let tower = |world: &mut GpuWorld, x: f32| {
        [0, 1, 2].map(|k| world.add(at(x, 0.5 + k as f32, 0.0), cuboid(0.5, 0.5, 0.5)).unwrap())
    };
    let [one, two] = [0.0, 5.0].map(|x| tower(&mut world, x));
    let states = go(&mut world, 2.0);
    assert!(states[1..].iter().all(State::is_sleeping), "{states:?}");
    // Take the lowest box of one tower away, and hit the other one on top.
    world.remove(one[0]).unwrap();
    let ball = at(2.0, 2.5, 0.0).velocity(Vec3::new(10.0, 0.0, 0.0)).mass(2000.0);
    world.add(ball, common::ball(0.3)).unwrap();
    let states = go(&mut world, 6.0);
    let height = |body: GpuBody| place(&states[body.index as usize]).y;
    close(height(one[1]), 0.5, 0.01);
    close(height(one[2]), 1.5, 0.01);
    assert!(place(&states[two[2].index as usize]).x > 5.5, "the hit did nothing");
    let still = |body: &GpuBody| states[body.index as usize].is_sleeping();
    // The ball may still roll against the others.
    assert!(one[1..].iter().all(still), "{states:?}");
}

#[test]
fn a_tall_stack_sleeps_for_minutes() {
    let mut world = gpu(64);
    floor(&mut world);
    for k in 0..30 {
        world.add(at(0.0, 0.5 + k as f32, 0.0), cuboid(0.5, 0.5, 0.5)).unwrap();
    }
    let early = go(&mut world, 6.0);
    let late = go(&mut world, 120.0);
    for (early, late) in early[1..].iter().zip(&late[1..]) {
        assert!(early.is_sleeping() && late.is_sleeping(), "{early:?} {late:?}");
        assert_eq!(early.center, late.center);
    }
}

#[test]
fn a_hit_goes_through_a_row_of_sleeping_boxes() {
    let mut world = gpu(16);
    let ground = Body::fixed().position(Vec3::new(0.0, -0.5, 0.0));
    world.add(ground, cuboid(50.0, 0.5, 50.0).friction(0.0)).unwrap();
    let row = [0, 1, 2, 3, 4].map(|k| {
        let body = at(0.5 * k as f32, 0.25, 0.0).mass(1.0);
        world.add(body, cuboid(0.25, 0.25, 0.25).friction(0.0)).unwrap().index as usize
    });
    assert!(go(&mut world, 1.0)[1..].iter().all(State::is_sleeping));
    let ram = at(-1.0, 0.25, 0.0).velocity(Vec3::new(5.0, 0.0, 0.0)).mass(5.0);
    world.add(ram, cuboid(0.25, 0.25, 0.25).friction(0.0)).unwrap();
    let states = go(&mut world, 1.0);
    // Together they keep the momentum: 5 kg at 5 m/s, then 10 kg.
    let total: f32 = row.iter().map(|&at| speed(&states[at]).x).sum::<f32>()
        + 5.0 * speed(states.last().unwrap()).x;
    close(total, 25.0, 0.05);
}

/// Step and wait for the reports, so that each step has its own.
fn watch(world: &mut GpuWorld, steps: u32, mut see: impl FnMut(u64, GpuEvent)) {
    for _ in 0..steps {
        world.step(STEP).unwrap();
        check(world);
        for &(step, event) in world.events() {
            see(step, event);
        }
    }
}

#[test]
fn contacts_report_like_in_the_cpu_world() {
    let mut world = with(Settings { sleep: None, ..Settings::default() }, 8);
    let ground = floor(&mut world);
    let body = at(0.0, 0.7, 0.0).mass(3.0);
    let body = world.add(body, cuboid(0.2, 0.2, 0.2).events(true)).unwrap();
    // This one has nothing to tell.
    world.add(at(3.0, 0.2, 0.0), cuboid(0.2, 0.2, 0.2)).unwrap();
    let mut log = Vec::new();
    watch(&mut world, 90, |step, event| log.push((step, event)));
    world.set_velocity(body, Vec3::new(0.0, 5.0, 0.0), Vec3::ZERO).unwrap();
    watch(&mut world, 20, |step, event| log.push((step, event)));
    let mut began = 0;
    let mut stayed = 0;
    let mut impulses = 0.0;
    for (at, (step, event)) in log.iter().enumerate() {
        match event {
            GpuEvent::ContactBegan(contact) => {
                began += 1;
                assert_eq!((at, contact.bodies), (0, [body, ground]));
                // It falls 0.5 m.
                close(*step as f32 * STEP, (2.0f32 * 0.5 / 9.81).sqrt(), 2.0 * STEP);
                assert!(contact.normal.distance(-Vec3::Y) < 1.0e-3, "{contact:?}");
                // Halfway in the gap that it closes within the step.
                assert!((0.0..0.03).contains(&contact.point.y), "{contact:?}");
                impulses += contact.impulse;
            }
            GpuEvent::ContactStayed(contact) => {
                stayed += 1;
                impulses += if *step <= 90 { contact.impulse } else { 0.0 };
                if (60..90).contains(step) {
                    let weight = 3.0 * 9.81 * STEP;
                    close(contact.impulse, weight, 0.02 * weight);
                }
            }
            GpuEvent::ContactEnded { bodies } => {
                assert_eq!((at, *bodies), (log.len() - 1, [body, ground]));
                assert!((91..=93).contains(step), "it left in step {step}");
            }
            other => panic!("{other:?}"),
        }
    }
    assert!(began == 1 && stayed > 50, "{log:?}");
    // The ground took all that gravity gave.
    let given = 3.0 * 9.81 * 1.5;
    close(impulses, given, 0.01 * given);
}

#[test]
fn sensors_notice_balls_and_kinematic_bodies() {
    let mut world = gpu(8);
    let zone = Body::fixed().position(Vec3::new(0.0, 5.0, 0.0));
    let zone = world.add(zone, cuboid(1.0, 0.5, 1.0).sensor(true)).unwrap();
    let falling = world.add(at(0.0, 8.0, 0.0), common::ball(0.1)).unwrap();
    let lift =
        Body::kinematic().position(Vec3::new(0.8, 3.0, 0.0)).velocity(Vec3::new(0.0, 1.0, 0.0));
    let lift = world.add(lift, cuboid(0.1, 0.1, 0.1)).unwrap();
    // Within its box, though not in it.
    let beside = at(1.08, 5.58, 1.08).gravity_scale(0.0);
    world.add(beside, common::ball(0.1)).unwrap();
    let mut log = Vec::new();
    watch(&mut world, 240, |step, event| log.push((step as f32 * STEP, event)));
    let when = |fall: f32| (2.0 * fall / 9.81).sqrt();
    let wanted = [
        (when(2.4), GpuEvent::SensorEntered { sensor: zone, other: falling }),
        (when(3.6), GpuEvent::SensorLeft { sensor: zone, other: falling }),
        (1.4, GpuEvent::SensorEntered { sensor: zone, other: lift }),
        (2.6, GpuEvent::SensorLeft { sensor: zone, other: lift }),
    ];
    assert_eq!(log.len(), 4, "{log:?}");
    for ((time, event), (right, expected)) in log.into_iter().zip(wanted) {
        assert_eq!(event, expected);
        close(time, right, 2.0 * STEP);
    }
    // It didn't slow down.
    let states = world.read_states();
    close(speed(&states[falling.index as usize]).y, -9.81 * 4.0, 0.05);
}

#[test]
fn events_name_the_right_bodies_when_places_are_used_again() {
    let mut world = weightless(4);
    let zone = Body::fixed();
    world.add(zone, cuboid(1.0, 1.0, 1.0).sensor(true)).unwrap();
    let first = world.add(at(0.0, 0.0, 0.0), common::ball(0.1)).unwrap();
    let mut log = Vec::new();
    // Without waiting, so that reports about the old body come later.
    for _ in 0..10 {
        world.step(STEP).unwrap();
        log.extend_from_slice(world.events());
    }
    world.remove(first).unwrap();
    world.step(STEP).unwrap();
    log.extend_from_slice(world.events());
    let second = world.add(at(0.5, 0.0, 0.0), common::ball(0.1)).unwrap();
    assert_eq!(first.index, second.index);
    watch(&mut world, 10, |step, event| log.push((step, event)));
    let about = |body: GpuBody| {
        log.iter()
            .filter_map(|(_, event)| match event {
                GpuEvent::SensorEntered { other, .. } if *other == body => Some('e'),
                GpuEvent::SensorLeft { other, .. } if *other == body => Some('l'),
                _ => None,
            })
            .collect::<String>()
    };
    assert_eq!(about(second), "e", "{log:?}");
    assert!(["", "el"].contains(&about(first).as_str()), "{log:?}");
}

#[test]
fn sensors_dont_slow_what_is_fast() {
    let mut world = weightless(4);
    for x in [2.0, 3.0] {
        let zone = Body::fixed().position(Vec3::new(x, 0.0, 0.0));
        world.add(zone, cuboid(0.2, 1.0, 1.0).sensor(true)).unwrap();
    }
    let shot = Body::dynamic().velocity(Vec3::new(120.0, 0.0, 0.0));
    let shot = world.add(shot, common::ball(0.1)).unwrap();
    let states = go(&mut world, 0.1);
    close(place(&states[shot.index as usize]).x, 12.0, 0.01);
}
