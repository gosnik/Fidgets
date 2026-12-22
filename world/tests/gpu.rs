//! The world on the GPU. Needs one that can compute.
#![cfg(feature = "gpu")]

mod common;
use common::*;
use fidgets::gpu::{
    Capacity, GpuBody, GpuEvent, GpuJoint, GpuWorld, Pipelines, State, request_device,
};
use fidgets::{Joint, JointKind, Motor, Spring};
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
            deepest = deepest.min(-overlap(pose, shape, other_pose, other));
        }
    }
    assert!(deepest > -0.02, "two bodies overlap by {}", -deepest);
    let moving = states[5..].iter().filter(|state| speed(state).length() > 0.1).count();
    assert!(moving < 12, "{moving} bodies still move");
}

/// A board on a floor under this many small boxes.
fn loaded_board(count: u32) -> (GpuWorld, GpuBody) {
    let settings = Settings { sleep: None, ..Settings::default() };
    let mut world = with(settings, count + 2);
    floor(&mut world);
    let body = Body::dynamic().position(Vec3::Y * 0.1);
    let board = world.add(body, cuboid(3.0, 0.1, 3.0)).unwrap();
    for k in 0..count {
        let place =
            Vec3::new((k % 14) as f32 - 6.5, 0.0, (k / 14) as f32 - (count / 28) as f32 + 0.5);
        let place = 0.42 * place;
        let body = Body::dynamic().position(place + Vec3::Y * 0.35);
        world.add(body, cuboid(0.15, 0.15, 0.15).density(3000.0)).unwrap();
    }
    (world, board)
}

#[test]
fn a_board_holds_far_more_than_32_boxes() {
    // Colors remember 32 contacts of a body. The others get one all the same.
    let (mut world, board) = loaded_board(140);
    let states = go(&mut world, 3.0);
    assert!(world.status().0.colors > 100);
    for state in &states[2..] {
        let high = place(state).y;
        assert!((high - 0.35).abs() < 0.006, "a box is at {high}");
        assert!(speed(state).length() < 0.02);
    }
    // Lifted, it takes all of them along, and feels the weight of all.
    world.set_velocity(board, Vec3::Y * 4.0, Vec3::ZERO).unwrap();
    let states = go(&mut world, 0.05);
    let slowest = states[2..].iter().map(|state| speed(state).y).fold(f32::MAX, f32::min);
    assert!(slowest > 0.4, "a box is left behind at {slowest}");
    let [plate, each] = [7.2f32 * 1000.0, 0.027 * 3000.0];
    let boxes = states[2..].iter().map(|state| each * speed(state).y).sum::<f32>();
    let push = plate * speed(&states[1]).y + boxes;
    let wanted = plate * 4.0 - (plate + 140.0 * each) * 9.81 * 0.05;
    assert!((push / wanted - 1.0).abs() < 0.01, "{push} N·s and not {wanted}");
}

#[test]
fn what_has_no_room_is_told() {
    let (mut world, _) = loaded_board(196);
    for _ in 0..4 {
        world.step(STEP).unwrap();
    }
    world.read_states();
    let lost = world.status().0.lost_contacts;
    assert!((1..=40).contains(&lost), "{lost} contacts are lost");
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

/// The twelve triangles of a cuboid.
fn hollow(size: Vec3) -> Shape {
    let sign = |bit: u32| if bit == 0 { -1.0 } else { 1.0 };
    let corners =
        (0..8u32).map(|k| size * Vec3::new(sign(k & 1), sign(k & 2), sign(k & 4))).collect();
    let faces =
        [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    let triangles = faces.iter().flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]]).collect();
    Shape::mesh(corners, triangles).unwrap()
}

#[test]
fn shapes_rest_on_a_mesh_as_on_a_box() {
    let mut world = gpu(1000);
    let flat = Collider::new(surface(20, 0.5, |_, _| 0.0));
    world.add(Body::fixed(), flat).unwrap();
    let lying = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let capsule = || Collider::new(Shape::capsule(0.5, 0.2).unwrap());
    let cases = [
        (at(-3.1, 0.4, 0.1), common::ball(0.3), 0.3),
        (at(-1.3, 0.4, 0.2), cuboid(0.4, 0.3, 0.6), 0.3),
        (at(0.8, 0.3, 0.3).rotation(lying), capsule(), 0.2),
        // Larger and smaller than the triangles.
        (at(3.0, 0.6, 0.0), cuboid(1.2, 0.5, 1.2), 0.5),
        (at(0.1, 0.1, -3.0), cuboid(0.05, 0.05, 0.05), 0.05),
    ];
    let bodies = cases.map(|(body, shape, height)| (world.add(body, shape).unwrap(), height));
    let early = go(&mut world, 2.0);
    let late = go(&mut world, 3.0);
    for (body, height) in bodies {
        let [before, after] = [&early, &late].map(|states| states[body.index as usize]);
        close(place(&after).y, height, 0.003);
        assert!(after.is_sleeping(), "{after:?}");
        assert!(place(&after).distance(place(&before)) < 0.003, "{before:?} {after:?}");
    }
}

#[test]
fn nothing_trips_over_the_seams_of_a_mesh() {
    let settings = Settings { sleep: None, ..Settings::default() };
    let mut world = with(settings, 4000);
    let flat = Collider::new(surface(40, 0.61, |_, _| 0.0)).friction(0.0);
    world.add(Body::fixed(), flat).unwrap();
    let speed_of = Vec3::new(5.0, 0.0, 0.7);
    let shapes = [
        common::ball(0.3),
        cuboid(0.3, 0.3, 0.3),
        cuboid(0.9, 0.3, 0.2),
        Collider::new(Shape::capsule(0.4, 0.3).unwrap()),
    ];
    let sliders: Vec<_> = (0..)
        .zip(shapes)
        .map(|(k, shape)| {
            let turn = if k == 3 { Quat::from_rotation_x(1.5707964) } else { Quat::IDENTITY };
            let body = at(-11.0, 0.3, 2.0 * k as f32 - 4.0).rotation(turn).velocity(speed_of);
            world.add(body, shape.friction(0.0)).unwrap()
        })
        .collect();
    for _ in 0..12 {
        let states = go(&mut world, 0.33);
        for (k, body) in sliders.iter().enumerate() {
            let state = &states[body.index as usize];
            assert!(speed(state).distance(speed_of) < 0.01, "{k}: {state:?}");
            assert!(spin(state).length() < 0.02, "{k}: {state:?}");
            close(place(state).y, 0.3, 0.003);
        }
    }
}

#[test]
fn a_box_of_triangles_is_like_a_box() {
    let size = Vec3::new(1.0, 0.5, 1.5);
    let lean = Quat::from_scaled_axis(Vec3::new(0.3, 0.2, 0.4));
    let run = |hollow_one: bool| {
        let mut world = gpu(64);
        floor(&mut world);
        let shape = if hollow_one { hollow(size) } else { Shape::cuboid(size).unwrap() };
        let block = Body::fixed().position(Vec3::new(0.0, 0.5, 0.0)).rotation(lean);
        world.add(block, Collider::new(shape)).unwrap();
        // One on top, others against its edges and corners from the side.
        let mut bodies =
            vec![world.add(at(0.0, 1.6, 0.0).rotation(lean), cuboid(0.3, 0.3, 0.3)).unwrap()];
        for k in 0..6 {
            let angle = k as f32 * std::f32::consts::PI / 3.0 + 0.2;
            let out = Vec3::new(angle.cos(), 0.0, angle.sin());
            let start = 4.0 * out + Vec3::new(0.0, 0.31, 0.0);
            let shape = if k % 2 == 0 { cuboid(0.3, 0.3, 0.3) } else { common::ball(0.3) };
            let body = Body::dynamic().position(start).velocity(-3.0 * out);
            bodies.push(world.add(body, shape.friction(0.2)).unwrap());
        }
        let states = go(&mut world, 1.2);
        bodies.iter().map(|body| states[body.index as usize]).collect::<Vec<_>>()
    };
    let (box_states, mesh_states) = (run(false), run(true));
    for (k, (one, other)) in box_states.iter().zip(&mesh_states).enumerate() {
        let far = place(one).distance(place(other));
        assert!(far < 0.1, "{k}: {far} m apart, {one:?} {other:?}");
        // None got into it.
        let inside = lean.inverse() * (place(other) - Vec3::new(0.0, 0.5, 0.0));
        assert!((inside.abs() - size).max_element() > 0.2, "{k} is inside at {inside}");
    }
}

#[test]
fn a_heap_stays_on_hills_and_is_the_same_every_time() {
    let run = || {
        let mut world = gpu(4000);
        // A bowl with bumps.
        let hills =
            |x: f32, z: f32| 0.04 * (x * x + z * z) + 0.3 * (1.7 * x).sin() * (1.3 * z).cos();
        world.add(Body::fixed(), Collider::new(surface(36, 0.5, hills))).unwrap();
        let bodies: Vec<_> = (0..300u32)
            .map(|k| {
                let (x, y, z) = (k % 6, k / 36, k / 6 % 6);
                let place = Vec3::new(x as f32 - 2.5, 2.0 + 0.8 * y as f32, z as f32 - 2.5);
                let shape = match k % 3 {
                    0 => common::ball(0.25),
                    1 => cuboid(0.3, 0.2, 0.25),
                    _ => Collider::new(Shape::capsule(0.2, 0.2).unwrap()),
                };
                world
                    .add(Body::dynamic().position(place + 0.05 * Vec3::Z * (k % 7) as f32), shape)
                    .unwrap()
            })
            .collect();
        let states = go(&mut world, 6.0);
        for body in &bodies {
            let state = &states[body.index as usize];
            let at = place(state);
            // The radius that fits into each shape, less the slope.
            assert!(at.y > hills(at.x, at.z) + 0.1, "fell through: {state:?}");
            assert!(at.x.abs() < 8.0 && at.z.abs() < 8.0, "out: {state:?}");
        }
        bodies.iter().map(|body| states[body.index as usize]).collect::<Vec<_>>()
    };
    assert!(run() == run(), "two runs differ");
}

#[test]
fn fast_bodies_dont_pass_a_mesh() {
    for speed in [20.0, 100.0, 400.0] {
        let mut world = weightless(1000);
        world.add(Body::fixed(), Collider::new(surface(16, 0.5, |_, _| 0.0))).unwrap();
        let shapes = [
            common::ball(0.1),
            cuboid(0.1, 0.1, 0.1),
            Collider::new(Shape::capsule(0.2, 0.1).unwrap()),
        ];
        let shots: Vec<_> = (0..12u32)
            .map(|k| {
                let start = Vec3::new(k as f32 * 0.57 - 3.0, 3.0, 0.13 * k as f32 - 1.0);
                let turn = Quat::from_scaled_axis(Vec3::new(0.3 * k as f32, 0.2, 0.1));
                let shot = Body::dynamic()
                    .position(start)
                    .rotation(turn)
                    .velocity(Vec3::new(0.0, -speed, 0.0));
                world.add(shot, shapes[k as usize % 3].clone()).unwrap()
            })
            .collect();
        let states = go(&mut world, 0.5);
        for (k, shot) in shots.iter().enumerate() {
            let state = &states[shot.index as usize];
            assert!(place(state).y > 0.05, "{k} at {speed} m/s: {state:?}");
        }
    }
}

#[test]
fn a_mesh_reports_and_goes_as_a_whole() {
    let mut world = gpu(1000);
    let ground = Collider::new(surface(10, 0.5, |_, _| 0.0)).events(true);
    let ground = world.add(Body::fixed(), ground).unwrap();
    let body = world.add(at(0.1, 0.4, 0.1).mass(2.0), cuboid(0.7, 0.4, 0.7)).unwrap();
    let mut log = Vec::new();
    watch(&mut world, 20, |step, event| log.push((step, event)));
    for (at, (step, event)) in log.iter().enumerate() {
        let contact = match event {
            GpuEvent::ContactBegan(contact) if at == 0 => contact,
            GpuEvent::ContactStayed(contact) if at > 0 => contact,
            other => panic!("{at}: {other:?}"),
        };
        assert_eq!(contact.bodies, [body, ground]);
        // One report for all triangles, with the whole weight.
        if *step > 10 {
            close(contact.impulse, 2.0 * 9.81 * STEP, 0.02);
            assert!(contact.point.distance(Vec3::new(0.1, 0.0, 0.1)) < 0.03, "{contact:?}");
        }
    }
    assert_eq!(log.len(), 20, "{log:?}");
    world.remove(ground).unwrap();
    let states = go(&mut world, 1.0);
    assert!(place(&states[body.index as usize]).y < -4.0, "it still stands on nothing");
    // Its places are free again.
    let again = Collider::new(surface(20, 0.5, |_, _| -10.0));
    world.add(Body::fixed(), again).unwrap();
}

/// Where a body gets that flies slowly at a mesh, and is stopped by it.
fn stopped_by(mesh: Shape, body: Body, shape: Collider) -> Vec3 {
    let mut world = weightless(1000);
    world.add(Body::fixed(), Collider::new(mesh)).unwrap();
    let body = world.add(body, shape).unwrap();
    place(&go(&mut world, 1.0)[body.index as usize])
}

#[test]
fn meshes_stop_bodies_at_rims_ridges_and_from_below() {
    let sheet = || surface(4, 0.5, |_, _| 0.0);
    let boxed = || cuboid(0.2, 0.2, 0.2);
    // From the side against the rim, which is at x = 1.
    let from_side = || Body::dynamic().velocity(Vec3::new(-3.0, 0.0, 0.0));
    for (shape, size) in [(common::ball(0.2), 0.2), (boxed(), 0.2)] {
        let body = from_side().position(Vec3::new(2.0, 0.0, 0.0));
        close(stopped_by(sheet(), body, shape).x, 1.0 + size, 0.01);
    }
    // Beside the middle it turns away, though never into the sheet.
    let body = from_side().position(Vec3::new(2.0, 0.0, 0.1));
    let x = stopped_by(sheet(), body, boxed()).x;
    assert!((1.19..1.5).contains(&x), "it got to {x}");
    // From below.

    for shape in [common::ball(0.2), boxed()] {
        let body = at(0.1, -1.0, 0.1).velocity(Vec3::new(0.0, 3.0, 0.0));
        // A box can turn away again, as it does from other boxes.
        let y = stopped_by(sheet(), body, shape).y;
        assert!((-0.6..-0.19).contains(&y), "it got to {y}");
    }
    // An edge of a box across a sharp ridge along Z. It is twice as deep
    // everywhere else, so that nothing but the two edges can touch.
    let roof = || surface(2, 1.0, |x, _| -3.0 * x.abs());
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let turned = Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
    let body = at(0.0, 1.0, 0.25).rotation(turned).velocity(Vec3::new(0.0, -3.0, 0.0));
    close(stopped_by(roof(), body, boxed()).y, 0.4 * half, 0.01);
}

#[test]
fn a_box_rests_on_spikes_under_its_face() {
    let mut world = gpu(1000);
    // Steep peaks 1 m apart, narrower than the box.
    let peak = |x: f32, z: f32| {
        let odd = |v: f32| (v / 0.5).round() as i32 % 2 != 0;
        if odd(x) && odd(z) { 0.5 } else { -0.5 }
    };
    world.add(Body::fixed(), Collider::new(surface(8, 0.5, peak))).unwrap();
    let body = world.add(at(0.0, 0.8, 0.0), cuboid(0.75, 0.2, 0.75)).unwrap();
    let state = go(&mut world, 3.0)[body.index as usize];
    close(place(&state).y, 0.7, 0.004);
    assert!(state.is_sleeping(), "{state:?}");
}

#[test]
fn a_box_rests_on_the_tips_of_round_cones() {
    // Four cones with many sides, so that no two of them bend much.
    for (sides, lean) in [(3u32, 0.0), (3, 0.5), (4, 0.4), (6, 0.0), (6, 0.5), (24, 0.0), (24, 0.4)]
    {
        let mut world = gpu(1000);
        let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
        for (x, z) in [(0.55, 0.5), (0.55, -0.5), (-0.55, 0.5), (-0.55, -0.5)] {
            let x = x - lean * f32::signum(x);
            let tip = vertices.len() as u32;
            vertices.push(Vec3::new(x + lean * x.signum(), 1.0, z));
            for k in 0..sides {
                let angle = (k as f32 + 0.3) * std::f32::consts::TAU / sides as f32;
                vertices.push(Vec3::new(x + 0.2 * angle.cos(), 0.0, z + 0.2 * angle.sin()));
                triangles.push([tip, tip + 1 + (k + 1) % sides, tip + 1 + k]);
            }
        }
        let cones = Collider::new(Shape::mesh(vertices, triangles).unwrap());
        world.add(Body::fixed(), cones).unwrap();
        let body = world.add(at(0.0, 1.3, 0.0), cuboid(0.75, 0.2, 0.75)).unwrap();
        let state = go(&mut world, 3.0)[body.index as usize];
        assert!(state.is_sleeping(), "{sides} sides, {lean}: {state:?}");
        close(place(&state).y, 1.2, 0.004);
    }
}

#[test]
fn bodies_rest_under_a_ceiling_of_triangles() {
    let mut world = gpu(1000);
    world.add(Body::fixed(), Collider::new(surface(12, 0.5, |_, _| 0.0))).unwrap();
    let lying = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let shapes = [
        (Quat::IDENTITY, cuboid(0.4, 0.2, 0.6)),
        (lying, Collider::new(Shape::capsule(0.6, 0.2).unwrap())),
        (Quat::IDENTITY, common::ball(0.2)),
    ];
    let bodies: Vec<_> = (0..)
        .zip(shapes)
        .map(|(k, (turn, shape))| {
            let body = at(1.7 * k as f32 - 1.6, -0.3, 0.1).rotation(turn).gravity_scale(-1.0);
            world.add(body, shape).unwrap()
        })
        .collect();
    let states = go(&mut world, 3.0);
    for (k, body) in bodies.iter().enumerate() {
        let state = &states[body.index as usize];
        close(place(state).y, -0.2, 0.003);
        assert!(state.is_sleeping(), "{k}: {state:?}");
    }
}

#[test]
fn a_capsule_leaves_a_mesh_on_the_side_of_its_middle() {
    for middle in [0.3f32, -0.3] {
        let mut world = weightless(1000);
        world.add(Body::fixed(), Collider::new(surface(4, 0.5, |_, _| 0.0))).unwrap();
        let shape = Collider::new(Shape::capsule(0.6, 0.1).unwrap());
        let body = world.add(at(0.1, middle, 0.15), shape).unwrap();
        let state = go(&mut world, 1.0)[body.index as usize];
        assert!(place(&state).y * middle.signum() > 0.65, "from {middle}: {state:?}");
    }
}

#[test]
fn balls_roll_over_a_row_of_corners() {
    for speed_now in [2.0, 20.0, 60.0] {
        let mut world = with(Settings { sleep: None, ..Settings::default() }, 1000);
        let flat = |cells| surface(cells, 2.0, |_, _| 0.0);
        // Three plates, one after the other.
        for x in [0.0, 24.0, 48.0] {
            let plate = Body::fixed().position(Vec3::new(x, 0.0, 0.0));
            world.add(plate, Collider::new(flat(12))).unwrap();
        }
        let body = at(-10.0, 0.3, 0.0).velocity(Vec3::new(speed_now, 0.0, 0.0)).spin(Vec3::new(
            0.0,
            0.0,
            -speed_now / 0.3,
        ));
        let ball = world.add(body, common::ball(0.3)).unwrap();
        for _ in 0..(68.0 / speed_now * 60.0).min(300.0) as u32 {
            world.step(STEP).unwrap();
            let state = world.read_states()[ball.index as usize];
            close(place(&state).y, 0.3, 1.0e-3);
            assert!((speed(&state).x / speed_now - 1.0).abs() < 0.005, "{state:?}");
        }
    }
}

/// The same bodies and joints in both worlds. Joints name bodies by number.
struct Twins {
    cpu: World,
    gpu: GpuWorld,
    cpu_bodies: Vec<BodyHandle>,
    gpu_bodies: Vec<GpuBody>,
    cpu_joints: Vec<fidgets::JointHandle>,
    gpu_joints: Vec<GpuJoint>,
}

fn twins(settings: Settings, bodies: &[(Body, Collider)], joints: &[Joint<usize>]) -> Twins {
    let mut cpu = World::new(settings).unwrap();
    let mut gpu = with(settings, 4000);
    let cpu_bodies: Vec<_> =
        bodies.iter().map(|(body, shape)| add(&mut cpu, body.clone(), shape.clone())).collect();
    let gpu_bodies: Vec<_> =
        bodies.iter().map(|(body, shape)| gpu.add(body.clone(), shape.clone()).unwrap()).collect();
    let (mut cpu_joints, mut gpu_joints) = (Vec::new(), Vec::new());
    for joint in joints {
        let one = Joint::new(joint.kind, joint.bodies.map(|at| cpu_bodies[at]), joint.frames);
        let two = Joint::new(joint.kind, joint.bodies.map(|at| gpu_bodies[at]), joint.frames);
        cpu_joints.push(cpu.add_joint(one.collide(joint.collide)).unwrap());
        gpu_joints.push(gpu.add_joint(two.collide(joint.collide)).unwrap());
    }
    Twins { cpu, gpu, cpu_bodies, gpu_bodies, cpu_joints, gpu_joints }
}

impl Twins {
    fn go(&mut self, seconds: f32) {
        run(&mut self.cpu, seconds);
        go(&mut self.gpu, seconds);
    }

    /// The largest distance and angle between bodies, and between the
    /// readings of joints, in m, rad and shares of the load.
    fn apart(&mut self) -> [f32; 4] {
        let states = self.gpu.read_states();
        let mut worst = [0.0f32; 4];
        for (one, two) in self.cpu_bodies.iter().zip(&self.gpu_bodies) {
            let one = self.cpu.body(*one).unwrap().pose();
            let two = self.gpu.pose(*two, &states[two.index as usize]).unwrap();
            worst[0] = worst[0].max(one.translation.distance(two.translation));
            let turn = one.rotation.inverse() * two.rotation;
            worst[1] =
                worst[1].max(2.0 * Vec3::new(turn.x, turn.y, turn.z).length().min(1.0).asin());
        }
        for (one, two) in self.cpu_joints.iter().zip(&self.gpu_joints) {
            let found = self.gpu.read_joint(*two).unwrap();
            worst[2] =
                worst[2].max((self.cpu.joint_position(*one).unwrap() - found.position).abs());
            let load = self.cpu.joint_load(*one).unwrap();
            for (one, two) in load.into_iter().zip(found.load) {
                // The bodies weigh about 500 N.

                worst[3] = worst[3].max((one - two).abs() / one.abs().max(500.0));
            }
        }
        worst
    }
}

#[test]
fn every_joint_does_what_it_does_on_the_cpu() {
    let spring = Spring::new(300.0, 4.0);
    let soft = Spring::new(20.0, 0.5);
    let hinge = |limits, motor| JointKind::Hinge { limits, motor };
    let slider = |limits, motor| JointKind::Slider { limits, motor };
    let kinds = [
        ("weld", JointKind::Weld { linear: None, angular: None }),
        ("soft weld", JointKind::Weld { linear: Some(spring), angular: Some(soft) }),
        ("half-soft weld", JointKind::Weld { linear: None, angular: Some(soft) }),
        ("other half-soft weld", JointKind::Weld { linear: Some(spring), angular: None }),
        ("ball", JointKind::Ball { swing: None, twist: None, spring: None }),
        ("cone", JointKind::Ball { swing: Some(0.4), twist: Some([-0.2, 0.3]), spring: None }),
        ("sprung ball", JointKind::Ball { swing: None, twist: None, spring: Some((soft, 4.0)) }),
        ("hinge", hinge(None, None)),
        ("hinge with limits", hinge(Some([-0.3, 0.5]), None)),
        ("hinge with a motor", hinge(None, Some(Motor::speed(3.0, 50.0)))),
        ("weak motor", hinge(None, Some(Motor::speed(3.0, 0.5)))),
        ("servo", hinge(None, Some(Motor::target(0.7, soft, 30.0)))),
        ("slider", slider(Some([-0.4, 0.6]), None)),
        ("driven slider", slider(None, Some(Motor::speed(0.5, 100.0)))),
        ("sprung slider", slider(None, Some(Motor::target(0.3, spring, 100.0)))),
        ("rope", JointKind::Distance { limits: [0.0, 1.3], spring: None }),
        ("coil", JointKind::Distance { limits: [0.2, 9.0], spring: Some((0.8, spring)) }),
        (
            "mount",
            JointKind::Mount {
                stiffness: Vec3::new(200.0, 400.0, 100.0),
                damping: Vec3::new(5.0, 2.0, 9.0),
            },
        ),
    ];
    for (name, kind) in kinds {
        let bodies = [
            (at(0.0, 3.0, 0.0), cuboid(0.1, 0.1, 0.1)),
            (at(0.9, 3.0, 0.1), cuboid(0.3, 0.1, 0.2)),
            (at(1.9, 3.0, 0.1), cuboid(0.2, 0.1, 0.3)),
        ];
        let mut bodies = bodies.to_vec();
        bodies[0].0 = Body::fixed().position(Vec3::new(0.0, 3.0, 0.0));
        let turn = Quat::from_euler(parry3d::glamx::EulerRot::XYZ, 0.3, 0.9, 0.2);
        let frames =
            |x: f32, y: f32| [x, y].map(|x| Pose::from_parts(Vec3::new(x, 0.05, 0.0), turn));
        let joints = [
            Joint::new(kind, [0, 1], frames(0.3, -0.6)),
            // The other way round, between two that move.
            Joint::new(kind, [2, 1], frames(-0.5, 0.5)),
        ];
        let settings = Settings { sleep: None, ..Settings::default() };
        let mut both = twins(settings, &bodies, &joints);
        // The CPU keeps an inertia until a body turned by some degrees. With a
        // new one every time the two differ 40 to 150 times less at the end.
        for (most, most_turned) in
            [(0.001, 0.003), (0.002, 0.005), (0.003, 0.015), (0.005, 0.03), (0.01, 0.05)]
        {
            both.go(0.2);
            let [far, turned, position, load] = both.apart();
            println!("{name}: {far} m, {turned} rad, reading {position}, load {load}");
            assert!(far < most && turned < most_turned, "{name}: {far} m and {turned} rad apart");
            // Where a limit stops a body, the peak can be in another step.
            let steady = !matches!(name, "cone" | "rope" | "slider" | "hinge with limits");
            assert!(
                position < 0.02 && (load < 0.05 || !steady),
                "{name}: readings {position}, {load} apart"
            );
        }
    }
}

#[test]
fn gears_keep_their_ratio_for_many_turns() {
    let axle = |x: f32| Body::fixed().position(Vec3::new(x, 0.0, 0.0));
    let wheel = |x: f32| Body::dynamic().position(Vec3::new(x, 0.0, 1.0));
    let bodies = [
        (axle(0.0), cuboid(0.1, 0.1, 0.1)),
        (wheel(0.0), cuboid(0.3, 0.3, 0.1)),
        (wheel(3.0), cuboid(0.6, 0.6, 0.1)),
    ];
    let z = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
    let frame = |x: f32, y: f32, z_at: f32| Pose::from_parts(Vec3::new(x, y, z_at), z);
    let hinge = |motor| JointKind::Hinge { limits: None, motor };
    let joints = [
        Joint::new(
            hinge(Some(Motor::speed(10.0, 1.0e5))),
            [0, 1],
            [frame(0.0, 0.0, 1.0), frame(0.0, 0.0, 0.0)],
        ),
        Joint::new(hinge(None), [0, 2], [frame(3.0, 0.0, 1.0), frame(0.0, 0.0, 0.0)]),
        Joint::new(JointKind::Gear { ratio: 2.5 }, [1, 2], [frame(0.0, 0.0, 0.0); 2]),
    ];
    let mut both = twins(Settings { gravity: Vec3::ZERO, ..Settings::default() }, &bodies, &joints);
    both.go(5.0);
    let [first, second] = [0, 1].map(|at| {
        let joint = both.gpu_joints[at];
        both.gpu.read_joint(joint).unwrap().position
    });
    close(first, 50.0, 0.5);
    close(first + 2.5 * second, 0.0, 0.02);
    // A jerk that the teeth can't hold within a step doesn't shift them.
    let wheel = both.gpu_bodies[2];
    both.gpu.set_velocity(wheel, Vec3::ZERO, Vec3::new(0.0, 0.0, 300.0)).unwrap();
    go(&mut both.gpu, 2.0);
    let [first, second] =
        [0, 1].map(|at| both.gpu.read_joint(both.gpu_joints[at]).unwrap().position);
    close(first + 2.5 * second, 0.0, 0.02);
}

/// A chain that hangs from a fixed body, with a ball as its load.
fn chain(world: &mut GpuWorld, place: Vec3, links: usize, load: f32) -> Vec<GpuBody> {
    let ball_joint = JointKind::Ball { swing: None, twist: None, spring: None };
    let mut chain = vec![world.add(Body::fixed().position(place), cuboid(0.1, 0.1, 0.1)).unwrap()];
    for link in 0..links {
        let last = link + 1 == links;
        let collider = cuboid(0.05, 0.1, 0.05);
        let collider = if last { collider.density(1000.0 * load) } else { collider };
        let body = Body::dynamic().position(place - Vec3::new(0.0, 0.2 * (link + 1) as f32, 0.0));
        let body = world.add(body, collider).unwrap();
        let above = Pose::from_translation(Vec3::new(0.0, -0.1, 0.0));
        let below = Pose::from_translation(Vec3::new(0.0, 0.1, 0.0));
        let joint = Joint::new(ball_joint, [chain[link], body], [above, below]);
        world.add_joint(joint).unwrap();
        chain.push(body);
    }
    chain
}

fn widest_gap(states: &[State], chain: &[GpuBody]) -> f32 {
    let end = |body: &GpuBody, side: f32| {
        let state = &states[body.index as usize];
        place(state) + Quat::from_array(state.rotation) * Vec3::new(0.0, 0.1 * side, 0.0)
    };
    chain
        .windows(2)
        .map(|pair| end(&pair[0], -1.0).distance(end(&pair[1], 1.0)))
        .fold(0.0, f32::max)
}

#[test]
fn many_chains_carry_heavy_loads_and_sleep() {
    // So many that the first colors get a dispatch of their own.
    let mut world = gpu(4000);
    let chains: Vec<_> = (0..320)
        .map(|at| {
            let place = Vec3::new((at % 20) as f32, 5.0, (at / 20) as f32);
            chain(&mut world, place, 10, 20.0)
        })
        .collect();
    let states = go(&mut world, 3.0);
    let gap = chains.iter().map(|chain| widest_gap(&states, chain)).fold(0.0, f32::max);
    assert!(gap < 0.004, "{gap} m");
    assert_eq!(world.status().0.asleep, 3200, "{:?}", world.status().0);
    // A hit at the end of one wakes that one and no other.
    let hit = *chains[7].last().unwrap();
    world.set_velocity(hit, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO).unwrap();
    go(&mut world, 0.3);
    assert_eq!(world.status().0.asleep, 3190, "{:?}", world.status().0);
}

#[test]
fn a_joint_breaks_above_its_load_only_and_tells() {
    let mut world = gpu(100);
    let top = world.add(Body::fixed().position(Vec3::new(0.0, 5.0, 0.0)), ball(0.1)).unwrap();
    let weld = JointKind::Weld { linear: None, angular: None };
    let mut hang = |x: f32, share: f32| {
        let body = world.add(at(x, 4.0, 0.0), cuboid(0.1, 0.1, 0.1)).unwrap();
        // 8 kg.
        let limit = share * 8.0 * 9.81;
        let frames = [Vec3::new(x, -1.0, 0.0), Vec3::ZERO].map(Pose::from_translation);
        let joint = Joint::new(weld, [top, body], frames).breaks_at(limit, f32::INFINITY);
        (body, world.add_joint(joint).unwrap())
    };
    let (strong, holds) = hang(1.0, 1.05);
    let (weak, breaks) = hang(-1.0, 0.95);
    let mut news = Vec::new();
    for _ in 0..60 {
        world.step(STEP).unwrap();
        news.extend_from_slice(world.events());
        world.read_states();
        news.extend_from_slice(world.events());
    }
    let states = world.read_states();
    close(place(&states[strong.index as usize]).y, 4.0, 1.0e-3);
    assert!(place(&states[weak.index as usize]).y < 0.0);
    assert!(world.joint(holds).is_some() && world.joint(breaks).is_none());
    let broken: Vec<_> = news
        .iter()
        .filter_map(|(step, event)| match event {
            GpuEvent::JointBroke { joint, bodies, force, .. } => {
                Some((*step, *joint, *bodies, *force))
            }
            _ => None,
        })
        .collect();
    broken.iter().for_each(|&(step, joint, bodies, force)| {
        assert!(joint == breaks && bodies == [top, weak] && step < 10);
        close(force, 8.0 * 9.81, 8.0);
    });
    assert!(!broken.is_empty() && broken.iter().all(|one| *one == broken[0]));
    // What it joined can touch again.
    let above = Pose::from_translation(Vec3::new(0.0, 5.3, 0.0));
    world.set_pose(weak, above).unwrap();
    world.set_velocity(weak, Vec3::ZERO, Vec3::ZERO).unwrap();
    let state = go(&mut world, 0.3)[weak.index as usize];
    close(place(&state).y, 5.2, 0.01);
    let [force, _] = world.read_joint(holds).unwrap().load;
    close(force, 8.0 * 9.81, 0.1);
}

#[test]
fn joints_come_and_go_and_wake_their_bodies() {
    let mut world = gpu(100);
    let top = world.add(Body::fixed().position(Vec3::new(0.0, 5.0, 0.0)), ball(0.1)).unwrap();
    let arm = world.add(at(1.0, 5.0, 0.0), cuboid(0.4, 0.05, 0.05)).unwrap();
    let z = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2);
    let frames = [Vec3::ZERO, Vec3::new(-1.0, 0.0, 0.0)].map(|at| Pose::from_parts(at, z));
    let servo = |angle| Some(Motor::target(angle, Spring::new(2.0e4, 4.0e3), 1.0e5));
    let kind = JointKind::Hinge { limits: None, motor: servo(0.0) };
    let hinge = world.add_joint(Joint::new(kind, [top, arm], frames)).unwrap();
    let state = go(&mut world, 3.0)[arm.index as usize];
    assert!(state.is_sleeping() && place(&state).y > 4.95, "{state:?}");
    // A new target wakes the arm.
    world.set_motor(hinge, servo(1.0)).unwrap();
    let state = go(&mut world, 3.0)[arm.index as usize];
    close(place(&state).y, 5.0 + 1.0f32.sin(), 0.01);
    assert!(state.is_sleeping());
    // Without the joint it falls.
    world.remove_joint(hinge).unwrap();
    assert!(world.remove_joint(hinge).is_err() && world.set_motor(hinge, None).is_err());
    let state = go(&mut world, 1.0)[arm.index as usize];
    close(place(&state).y, 5.0 + 1.0f32.sin() - 0.5 * 9.81, 0.1);
    // Joints go with their bodies, and their places are used again.
    let again = world.add_joint(Joint::new(kind, [top, arm], frames)).unwrap();
    world.remove(arm).unwrap();
    assert!(world.joint(again).is_none());
    assert!(world.add_joint(Joint::new(kind, [top, arm], frames)).is_err());
    assert!(world.add_joint(Joint::new(kind, [top, top], frames)).is_err());
    go(&mut world, 0.1);
}

#[test]
fn joined_bodies_only_touch_if_they_should() {
    for (collide, distance) in [(false, 0.0), (true, 0.4)] {
        let mut world = weightless(100);
        // Another one before, so that the lists don't start at the first body.
        world.add(at(9.0, 0.0, 0.0), ball(0.2)).unwrap();
        let bodies = [-1.0, 1.0].map(|x| world.add(at(x, 0.0, 0.0), ball(0.2)).unwrap());
        let pull = Some((0.0, Spring::new(500.0, 100.0)));
        let kind = JointKind::Distance { limits: [0.0, 9.0], spring: pull };
        let joint = Joint::new(kind, bodies, [Pose::IDENTITY; 2]).collide(collide);
        world.add_joint(joint).unwrap();
        let states = go(&mut world, 3.0);
        let [a, b] = bodies.map(|body| place(&states[body.index as usize]));
        close(a.distance(b), distance, 0.01);
    }
}

#[test]
fn a_chain_that_is_thrown_at_a_wall_stops_in_one_piece() {
    // How far a joint opens depends on the smallest things. The test of the
    // same name in joints.rs looks at more speeds.
    let ball_joint = JointKind::Ball { swing: None, twist: None, spring: None };
    let below = Vec3::new(0.0, 0.2, 0.0);
    let above = Vec3::new(-0.05, -0.2, 0.0);
    for thrown in [60.0, 150.0, 300.0] {
        let mut world = weightless(100);
        let wall = Body::fixed().position(Vec3::new(5.0, 0.0, 0.0));
        world.add(wall, cuboid(0.01, 5.0, 5.0)).unwrap();
        let mut chain: Vec<GpuBody> = Vec::new();
        for k in 0..6 {
            let link = at(0.05 * k as f32, 0.4 * k as f32, 0.0)
                .velocity(Vec3::new(thrown, 0.0, 0.0))
                .mass(1.0);
            let link = world.add(link, cuboid(0.04, 0.15, 0.04)).unwrap();
            if let Some(&last) = chain.last() {
                let frames = [below, above].map(Pose::from_translation);
                world.add_joint(Joint::new(ball_joint, [last, link], frames)).unwrap();
            }
            chain.push(link);
        }
        let mut gap = 0.0;
        let mut widest = 0.0f32;
        for _ in 0..60 {
            world.step(STEP).unwrap();
            let states = world.read_states();
            let end = |body: GpuBody, arm: Vec3| {
                let state = &states[body.index as usize];
                assert!(place(state).x < 5.0, "{thrown} m/s: a link passed the wall");
                place(state) + Quat::from_array(state.rotation) * arm
            };
            let gaps = chain.windows(2).map(|two| end(two[0], below).distance(end(two[1], above)));
            gap = gaps.fold(0.0, f32::max);
            widest = widest.max(gap);
        }
        println!("{thrown} m/s: {widest} m, then {gap} m");
        assert!(widest < 0.4, "{thrown} m/s: a joint opened by {widest} m");
        assert!(gap < 0.01, "{thrown} m/s: a joint is still open by {gap} m");
    }
}

#[test]
fn joined_bodies_pass_each_other_at_any_speed() {
    let mut world = weightless(100);
    let still = world.add(at(0.0, 0.0, 0.0), ball(0.2)).unwrap();
    let thrown = at(-1.0, 0.0, 0.0).velocity(Vec3::new(120.0, 0.0, 0.0)).continuous(true);
    let thrown = world.add(thrown, ball(0.2)).unwrap();
    let rope = JointKind::Distance { limits: [0.0, 9.0], spring: None };
    world.add_joint(Joint::new(rope, [still, thrown], [Pose::IDENTITY; 2])).unwrap();
    let states = go(&mut world, 2.0 * STEP);
    close(place(&states[thrown.index as usize]).x, 3.0, 1.0e-3);
}

fn hull(points: &[Vec3]) -> Collider {
    Collider::new(Shape::convex_hull(points).unwrap())
}

fn corners_of(half: Vec3) -> Vec<Vec3> {
    let sign = |k: usize, bit: usize| if k >> bit & 1 == 0 { -1.0 } else { 1.0 };
    (0..8).map(|k| half * Vec3::new(sign(k, 0), sign(k, 1), sign(k, 2))).collect()
}

/// A prism along Y with this many sides.
fn prism(sides: usize, radius: f32, half: f32) -> Vec<Vec3> {
    let turn = std::f32::consts::TAU / sides as f32;
    let place = |k: usize, y: f32| {
        Vec3::new(radius * (turn * k as f32).cos(), y, radius * (turn * k as f32).sin())
    };
    (0..sides).flat_map(|k| [place(k, -half), place(k, half)]).collect()
}

/// Points like from dice, always the same for a number.
fn rubble(seed: u32, corners: usize, size: f32) -> Vec<Vec3> {
    let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    (0..corners)
        .map(|_| {
            let place = Vec3::new(next(), next(), next());
            size * place.normalize_or(Vec3::X) * (0.8 + 0.2 * next().abs())
        })
        .collect()
}

#[test]
fn a_box_as_a_hull_does_what_a_box_does() {
    // The same fall onto the same things, once as boxes and once as hulls.
    let half = Vec3::new(0.3, 0.2, 0.25);
    let run = |as_hull: bool| {
        let mut world = gpu(64);
        floor(&mut world);
        let shape = || if as_hull { hull(&corners_of(half)) } else { cuboid(0.3, 0.2, 0.25) };
        world.add(Body::fixed().position(Vec3::new(3.0, 0.3, 0.0)), ball(0.3)).unwrap();
        let lying = Collider::new(Shape::capsule(0.5, 0.2).unwrap());
        let turn = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let post = Body::fixed().position(Vec3::new(6.0, 0.2, 0.0)).rotation(turn);
        world.add(post, lying).unwrap();
        for k in 0..4 {
            let turn = Quat::from_scaled_axis(Vec3::new(0.3, 0.1 * k as f32, 0.2));
            let place = Vec3::new(3.0 * k as f32 + 0.05, 1.2, 0.03);
            world.add(Body::dynamic().position(place).rotation(turn), shape()).unwrap();
        }
        for k in 0..6 {
            let place = Vec3::new(-4.0, 0.2 + 0.4 * k as f32, 0.0);
            world.add(Body::dynamic().position(place), shape()).unwrap();
        }
        [0.45, 4.0].map(|seconds| go(&mut world, seconds)[3..].to_vec())
    };
    let (boxes, hulls) = (run(false), run(true));
    // Shortly after the first hit they are still the same.
    for (one, two) in boxes[0].iter().zip(&hulls[0]) {
        assert!(place(one).distance(place(two)) < 2.0e-3, "{one:?} {two:?}");
        assert!(spin(one).distance(spin(two)) < 0.1, "{one:?} {two:?}");
    }
    for (k, state) in hulls[1].iter().enumerate() {
        assert!(speed(state).length() < 0.01, "hull {k} still moves: {state:?}");
        if k >= 4 {
            let wanted = Vec3::new(-4.0, 0.2 + 0.4 * (k - 4) as f32, 0.0);
            assert!(place(state).distance(wanted) < 0.01, "hull {k} is at {}", place(state));
        }
    }
}

#[test]
fn hulls_rest_on_every_ground_and_carry_every_shape() {
    let shape = || hull(&prism(6, 0.4, 0.25));
    let mesh = surface(10, 0.8, |_, _| 0.0);
    let grounds = [
        Collider::new(Shape::half_space(Vec3::Y).unwrap()),
        cuboid(4.0, 0.5, 4.0).pose(Pose::from_translation(Vec3::Y * -0.5)),
        hull(&prism(8, 4.0, 0.5)).pose(Pose::from_translation(Vec3::Y * -0.5)),
        Collider::new(mesh),
    ];
    for (which, ground) in grounds.into_iter().enumerate() {
        let mut world = gpu(400);
        world.add(Body::fixed(), ground).unwrap();
        let mut wanted = Vec::new();
        let mut add = |place: Vec3, turn: Quat, collider: Collider| {
            let body = Body::dynamic().position(place + Vec3::Y * 0.01).rotation(turn);
            wanted.push((world.add(body, collider).unwrap(), place));
        };
        let flat = Quat::IDENTITY;
        add(Vec3::new(-1.5, 0.25, 0.1), flat, shape());
        // Lying on one of its sides.
        let side = 0.4 * (std::f32::consts::PI / 6.0).cos();
        let lying = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        add(Vec3::new(0.0, side, 1.5), lying, shape());
        // Each of these has another shape on top.
        let on = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let tops = [
            (cuboid(0.2, 0.1, 0.2), flat, 0.1),
            (ball(0.15), flat, 0.15),
            (Collider::new(Shape::capsule(0.15, 0.1).unwrap()), on, 0.1),
            (shape(), flat, 0.25),
        ];
        for (k, (top, turn, height)) in tops.into_iter().enumerate() {
            let place = Vec3::new(k as f32 - 1.5, 0.25, -1.3);
            add(place, flat, shape());
            add(place + Vec3::Y * (0.25 + height), turn, top);
        }
        let states = go(&mut world, 3.0);
        for (k, (body, wanted)) in wanted.iter().enumerate() {
            let state = &states[body.index as usize];
            let off = place(state).distance(*wanted);
            assert!(off < 0.012, "ground {which}: body {k} is {off} m off: {state:?}");
            assert!(speed(state).length() < 5.0e-3, "ground {which}: body {k}: {state:?}");
        }
    }
}

/// How deep the deepest two of these overlap.
fn deepest(bodies: &[(Pose, Shape)]) -> f32 {
    let mut deepest = 0.0f32;
    for (at, (pose, shape)) in bodies.iter().enumerate() {
        for (other_pose, other) in &bodies[at + 1..] {
            deepest = deepest.max(overlap(pose, shape, other_pose, other));
        }
    }
    deepest
}

#[test]
fn a_heap_of_rubble_settles_like_on_the_cpu() {
    let mut bodies = vec![(Body::fixed().position(Vec3::Y * -0.5), cuboid(20.0, 0.5, 20.0))];
    for (x, z, long, wide) in
        [(-2.2, 0.0, 0.2, 2.4), (2.2, 0.0, 0.2, 2.4), (0.0, -2.2, 2.4, 0.2), (0.0, 2.2, 2.4, 0.2)]
    {
        let wall = Body::fixed().position(Vec3::new(x, 2.0, z));
        bodies.push((wall, cuboid(long, 2.0, wide)));
    }
    for k in 0..320u32 {
        let place = Vec3::new((k % 5) as f32 - 2.0, 0.0, (k / 5 % 5) as f32 - 2.0) * 0.78;
        let place = place + Vec3::Y * (0.5 + 0.75 * (k / 25) as f32);
        let shape = match k % 4 {
            0 => cuboid(0.2, 0.25, 0.15),
            1 => ball(0.22),
            _ => hull(&rubble(k, 8 + k as usize % 24, 0.34)),
        };
        bodies.push((Body::dynamic().position(place).spin(Vec3::new(1.0, 0.3, 0.7)), shape));
    }
    let mut twins = twins(Settings::default(), &bodies, &[]);
    twins.go(8.0);
    let states = twins.gpu.read_states();
    let end = |poses: Vec<Pose>| {
        let solids: Vec<_> =
            poses.iter().zip(&bodies).map(|(pose, (_, own))| (*pose, own.shape.clone())).collect();
        let heights = poses[5..].iter().map(|pose| pose.translation.y);
        (deepest(&solids[5..]), heights.sum::<f32>() / 320.0, solids)
    };
    let pose = |body: &GpuBody| twins.gpu.pose(*body, &states[body.index as usize]).unwrap();
    let (deep, high, solids) = end(twins.gpu_bodies.iter().map(pose).collect());
    let pose = |body: &BodyHandle| twins.cpu.body(*body).unwrap().pose();
    let (cpu_deep, cpu_high, _) = end(twins.cpu_bodies.iter().map(pose).collect());
    println!("overlap {deep} m, on the CPU {cpu_deep} m; mean height {high} m and {cpu_high} m");
    assert!(deep < 0.02 && deep < 2.0 * cpu_deep + 0.01, "two overlap by {deep} m");
    assert!((high / cpu_high - 1.0).abs() < 0.05, "the heap is {high} m high, not {cpu_high} m");
    for (k, (pose, _)) in solids[5..].iter().enumerate() {
        let far = pose.translation.x.abs().max(pose.translation.z.abs());
        assert!(pose.translation.y > 0.08 && far < 2.0, "body {k} left: {pose:?}");
    }
    let moving = states[5..].iter().filter(|state| speed(state).length() > 0.1).count();
    assert!(moving < 8, "{moving} bodies still move");
}

#[test]
fn fast_hulls_dont_pass_thin_walls() {
    for speed in [30.0, 120.0, 400.0] {
        let mut world = weightless(16);
        world.add(Body::fixed(), cuboid(0.005, 3.0, 3.0)).unwrap();
        // And a wall that is a hull itself.
        let wall = hull(&corners_of(Vec3::new(0.005, 3.0, 3.0)));
        world.add(Body::fixed().position(Vec3::new(20.0, 0.0, 0.0)), wall).unwrap();
        let shapes = [hull(&prism(5, 0.1, 0.06)), hull(&rubble(7, 12, 0.12)), ball(0.1)];
        let mut bodies = Vec::new();
        for (x, limit) in [(-1.37, 0.0), (18.63, 20.0)] {
            for (k, shape) in shapes.iter().enumerate() {
                let body = at(x, 1.2 * k as f32 - 1.2, 0.1)
                    .velocity(Vec3::X * speed)
                    .spin(Vec3::new(3.0, 5.0, 40.0));
                bodies.push((world.add(body, shape.clone()).unwrap(), limit));
            }
        }
        let states = go(&mut world, 0.2);
        for (body, limit) in bodies {
            let state = &states[body.index as usize];
            assert!(place(state).x < limit, "{speed} m/s: {body:?} is at {}", place(state));
        }
    }
}

/// A table: a top on four legs, as one body.
fn table() -> Vec<Collider> {
    let shift = |x: f32, y: f32, z: f32| Pose::from_translation(Vec3::new(x, y, z));
    let mut parts = vec![cuboid(0.6, 0.05, 0.4).pose(shift(0.0, 0.75, 0.0))];
    for (x, z) in [(-0.5, -0.3), (0.5, -0.3), (-0.5, 0.3), (0.5, 0.3)] {
        parts.push(cuboid(0.05, 0.35, 0.05).pose(shift(x, 0.35, z)));
    }
    parts
}

#[test]
fn bodies_of_several_colliders_move_like_on_the_cpu() {
    // The table flies and turns freely, then lands. A stool is a hull with
    // legs of capsules, and a dumbbell has one collider of three shapes.
    let shift = |x: f32, y: f32| Pose::from_translation(Vec3::new(x, y, 0.0));
    let bar = Shape::compound(&[
        (shift(-0.4, 0.0), Shape::ball(0.2).unwrap()),
        (shift(0.0, 0.0), Shape::cuboid(Vec3::new(0.4, 0.05, 0.05)).unwrap()),
        (shift(0.4, 0.0), Shape::ball(0.15).unwrap()),
    ])
    .unwrap();
    let leg = |x: f32| Collider::new(Shape::capsule(0.2, 0.06).unwrap()).pose(shift(x, 0.26));
    let stool = vec![hull(&prism(7, 0.35, 0.05)).pose(shift(0.0, 0.55)), leg(-0.2), leg(0.2)];
    let bodies = [(table(), 0.0), (stool, 3.0), (vec![Collider::new(bar)], 6.0)];
    let (mut cpu, mut gpu) = (common::world(), gpu(64));
    let ground = || cuboid(50.0, 0.5, 50.0);
    add(&mut cpu, Body::fixed().position(Vec3::Y * -0.5), ground());
    floor(&mut gpu);
    let mut pairs = Vec::new();
    for (parts, x) in &bodies {
        let body = Body::dynamic()
            .position(Vec3::new(*x, 1.5, 0.0))
            .rotation(Quat::from_scaled_axis(Vec3::new(0.2, 0.1, 0.1)))
            .spin(Vec3::new(0.4, 1.0, -0.3));
        let same = cpu.add_body(body.clone()).unwrap();
        for part in parts {
            cpu.add_collider(same, part.clone()).unwrap();
        }
        pairs.push((same, gpu.add_with(body, parts).unwrap()));
    }
    let apart = |cpu: &World, gpu: &mut GpuWorld| {
        let states = gpu.read_states();
        let worst = |(one, two): &(BodyHandle, GpuBody)| {
            let one = cpu.body(*one).unwrap().pose();
            let two = gpu.pose(*two, &states[two.index as usize]).unwrap();
            let far = one.translation.distance(two.translation);
            far + one.rotation.angle_between(two.rotation)
        };
        pairs.iter().map(worst).fold(0.0, f32::max)
    };
    // Nothing touches the ground yet, then two have hit it. What follows
    // depends too much on the smallest differences.
    for (seconds, limit) in [(0.4, 2.0e-3), (0.1, 2.0e-3)] {
        run(&mut cpu, seconds);
        go(&mut gpu, seconds);
        let found = apart(&cpu, &mut gpu);
        assert!(found < limit, "CPU and GPU are {found} apart");
    }
    // A table that falls a little askew ends up on its legs.
    let turn = Quat::from_scaled_axis(Vec3::new(0.1, 0.4, 0.05));
    let place = Vec3::new(-5.0, 0.2, 0.0);
    let table = gpu.add_with(Body::dynamic().position(place).rotation(turn), &table()).unwrap();
    let states = go(&mut gpu, 4.0);
    let still = |state: &State| speed(state).length() < 0.01;
    assert!(still(&states[table.index as usize]) && still(&states[pairs[0].1.index as usize]));
    let pose = gpu.pose(table, &states[table.index as usize]).unwrap();
    assert!(pose.translation.y.abs() < 3.0e-3, "the table doesn't stand: {pose:?}");
    assert!((pose.rotation * Vec3::Y).y > 0.99999, "the table leans: {pose:?}");
}

#[test]
fn a_table_carries_things_between_and_on_its_legs() {
    let mut world = gpu(128);
    floor(&mut world);
    // More things than colors for one body, with the parts all over the list.
    let ball_below = world.add(at(0.0, 0.15, 0.3), ball(0.15)).unwrap();
    let table = world.add_with(at(0.0, 0.0, 0.0).mass(20.0), &table()).unwrap();
    let mut on = Vec::new();
    for k in 0..40u32 {
        let (x, z) = ((k % 8) as f32 - 3.5, (k / 8) as f32 - 2.0);
        let place = Vec3::new(0.14 * x, 0.85, 0.14 * z);
        let body = Body::dynamic().position(place).mass(0.5);
        on.push(world.add(body, cuboid(0.05, 0.05, 0.05)).unwrap());
    }
    let states = go(&mut world, 3.0);
    for body in &on {
        close(place(&states[body.index as usize]).y, 0.85, 5.0e-3);
    }
    // The ball is under the table and not inside of anything.
    assert!(place(&states[ball_below.index as usize]).distance(Vec3::new(0.0, 0.15, 0.3)) < 5.0e-3);
    // The table takes the ball along with a leg.
    world.set_velocity(table, Vec3::X * 5.0, Vec3::ZERO).unwrap();
    let states = go(&mut world, 0.4);
    assert!(place(&states[ball_below.index as usize]).x > 0.02, "a leg went through the ball");
    // All parts go together.
    world.remove(table).unwrap();
    let states = go(&mut world, 1.5);
    for body in &on {
        assert!(place(&states[body.index as usize]).y < 0.3, "something still holds a box");
    }
}

#[test]
fn fast_bodies_of_several_colliders_stop_at_walls() {
    for speed in [40.0, 200.0] {
        let mut world = weightless(32);
        world.add(Body::fixed(), cuboid(0.005, 3.0, 3.0)).unwrap();
        // The far end of the bar comes first, and the middle later.
        let end = |x: f32| ball(0.08).pose(Pose::from_translation(Vec3::new(x, 0.0, 0.0)));
        let body = at(-2.2, 0.0, 0.0).velocity(Vec3::X * speed);
        let bar = world.add_with(body, &[end(-0.7), end(0.7)]).unwrap();
        let state = go(&mut world, 0.2)[bar.index as usize];
        assert!(place(&state).x < -0.7 - 0.05, "{speed} m/s: it is at {}", place(&state));
    }
}

#[test]
fn a_sensor_goes_along_with_its_body_and_events_name_whole_bodies() {
    let mut world = weightless(32);
    let shift = |x: f32| Pose::from_translation(Vec3::new(x, 0.0, 0.0));
    let first = [ball(0.2).pose(shift(0.0)).events(true), ball(0.2).pose(shift(0.3)).events(true)];
    let mut eye = ball(0.5).pose(shift(1.0));
    eye.sensor = true;
    let hunter = [eye, ball(0.2).events(true), ball(0.2).pose(shift(-0.3)).events(true)];
    let body = at(0.0, 0.0, 0.0).velocity(Vec3::X * 2.0);
    let hunter = world.add_with(body, &hunter).unwrap();
    let prey = world.add_with(at(3.0, 0.0, 0.0), &first).unwrap();
    let (mut seen, mut hits, mut ends) = (Vec::new(), Vec::new(), 0);
    watch(&mut world, 150, |step, event| match event {
        GpuEvent::SensorEntered { sensor, other } => seen.push((step, sensor, other)),
        GpuEvent::ContactBegan(contact) => hits.push((step, contact)),
        GpuEvent::ContactEnded { .. } => ends += 1,
        _ => {}
    });
    // Its eye reaches 1.5 m ahead, and the prey begins at 2.8 m.
    assert_eq!(seen.len(), 1, "{seen:?}");
    let (step, sensor, other) = seen[0];
    assert_eq!((sensor, other), (hunter, prey));
    close(step as f32 * STEP, 1.3 / 2.0, 0.04);
    assert_eq!((hits.len(), ends), (1, 0), "{hits:?}");
    let (step, contact) = hits[0];
    assert_eq!(contact.bodies, [hunter, prey]);
    close(step as f32 * STEP, 2.6 / 2.0, 0.04);
    assert!(contact.normal.x > 0.99, "{contact:?}");
}

#[test]
fn contacts_name_bodies_in_the_same_order_whichever_part_touches() {
    let mut world = weightless(16);
    let shift = |x: f32| Pose::from_translation(Vec3::new(x, 0.0, 0.0));
    // The second collider of the pair gets a place behind the other body, and
    // the first one a place before it.
    let first = world.add(at(-9.0, 0.0, 0.0), ball(0.1)).unwrap();
    let lone = world.add(at(1.0, 0.0, 0.0), ball(0.2).events(true)).unwrap();
    let last = world.add(at(9.0, 0.0, 0.0), ball(0.1)).unwrap();
    world.remove(last).unwrap();
    world.remove(first).unwrap();
    world.step(STEP).unwrap();
    let parts = [ball(0.2).pose(shift(-0.3)), ball(0.2).pose(shift(0.3))];
    let body = at(0.0, 0.0, 0.0).velocity(Vec3::X);
    let pair = world.add_with(body, &parts).unwrap();
    assert!(pair.index < lone.index);
    let mut hits = Vec::new();
    watch(&mut world, 60, |_, event| {
        if let GpuEvent::ContactBegan(contact) = event {
            hits.push(contact);
        }
    });
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].bodies, [pair, lone]);
    assert!(hits[0].normal.x > 0.99, "{:?}", hits[0]);
}

#[test]
fn hulls_lie_on_hills_like_on_the_cpu() {
    // Ridges and tips meet the edges of the hulls, not only their faces.
    let hills = surface(24, 0.5, |x, z| 0.35 * ((2.1 * x).sin() * (1.7 * z).cos()).abs());
    let mut bodies = vec![(Body::fixed(), Collider::new(hills).friction(1.0))];
    for k in 0..64u32 {
        let place = Vec3::new((k % 8) as f32 - 3.5, 0.9, (k / 8) as f32 - 3.5) * Vec3::splat(1.1);
        let shape = hull(&rubble(k + 50, 10, 0.4)).friction(1.0);
        bodies.push((Body::dynamic().position(place), shape));
    }
    let mut twins = twins(Settings::default(), &bodies, &[]);
    twins.go(5.0);
    let states = twins.gpu.read_states();
    let ground = &**bodies[0].1.shape.as_parry();
    let deep = |pose: &Pose, shape: &Shape| {
        let found =
            parry3d::query::contact(&Pose::IDENTITY, ground, pose, &**shape.as_parry(), 0.0);
        found.unwrap().map_or(0.0, |found| -found.dist)
    };
    let (mut worst, mut sums) = ([0.0f32; 2], [0.0f32; 2]);
    for (k, (_, collider)) in bodies.iter().enumerate().skip(1) {
        let state = &states[twins.gpu_bodies[k].index as usize];
        let on_gpu = twins.gpu.pose(twins.gpu_bodies[k], state).unwrap();
        let on_cpu = twins.cpu.body(twins.cpu_bodies[k]).unwrap().pose();
        for (at, pose) in [on_gpu, on_cpu].iter().enumerate() {
            worst[at] = worst[at].max(deep(pose, &collider.shape));
            sums[at] += pose.translation.y / 64.0;
        }
        assert!(speed(state).length() < 0.05, "hull {k} moves: {state:?}");
    }
    println!("depth {worst:?}, mean height {sums:?}");
    assert!(worst[0] < 1.5 * worst[1].max(0.01), "a hull is {} m in the hills", worst[0]);
    assert!((sums[0] - sums[1]).abs() < 0.02, "mean heights {sums:?}");
}

#[test]
fn hulls_come_and_go() {
    let mut world = gpu(300);
    floor(&mut world);
    // Many shapes over time, so that places in the list are used again.
    let mut held: Vec<GpuBody> = Vec::new();
    // Some stay all the time, behind others in the list that go.
    let first = world.add(at(-3.0, 1.0, 0.0), hull(&rubble(1000, 30, 0.3))).unwrap();
    let mut kept = Vec::new();
    for k in 0..6u32 {
        let place = Vec3::new(-6.0, 0.3 + 0.41 * k as f32, 0.0);
        let body = Body::dynamic().position(place).can_sleep(false);
        kept.push(world.add(body, hull(&prism(3 + k as usize, 0.3, 0.2))).unwrap());
    }
    world.step(STEP).unwrap();
    world.remove(first).unwrap();
    for round in 0..40u32 {
        for body in held.drain(..) {
            world.remove(body).unwrap();
        }
        for k in 0..20u32 {
            let place = Vec3::new((k % 5) as f32, 0.6, (k / 5) as f32);
            let shape = hull(&rubble(round * 20 + k + 1, 20, 0.3));
            held.push(world.add(Body::dynamic().position(place), shape).unwrap());
        }
        world.step(STEP).unwrap();
    }
    let states = go(&mut world, 3.0);
    for body in held {
        let state = &states[body.index as usize];
        assert!((0.1..0.32).contains(&place(state).y), "{state:?}");
    }
    for (k, body) in kept.iter().enumerate() {
        close(place(&states[body.index as usize]).y, 0.2 + 0.4 * k as f32, 0.01);
    }
}

#[test]
fn what_the_gpu_can_t_do_is_refused() {
    let mut world = gpu(16);
    let refused = [
        (Body::dynamic(), vec![Collider::new(Shape::cylinder(0.5, 0.2).unwrap())]),
        (Body::dynamic(), vec![Collider::new(Shape::cone(0.5, 0.2).unwrap())]),
        (Body::dynamic(), vec![hull(&prism(40, 0.5, 0.2))]),
        (Body::dynamic(), vec![hull(&rubble(3, 200, 0.5))]),
        (Body::dynamic(), vec![Collider::new(Shape::half_space(Vec3::Y).unwrap())]),
        (Body::dynamic(), vec![Collider::new(surface(2, 1.0, |_, _| 0.0))]),
        (Body::dynamic(), vec![]),
        (Body::dynamic().lock_turning([true; 3]), vec![ball(0.2)]),
        (Body::dynamic(), vec![ball(0.1); 17]),
    ];
    for (k, (body, parts)) in refused.into_iter().enumerate() {
        assert!(world.add_with(body, &parts).is_err(), "case {k} was taken");
    }
    // Nothing of them stays behind.
    for _ in 0..16 {
        world.add(Body::dynamic(), hull(&prism(4, 0.1, 0.1))).unwrap();
    }
    assert!(world.add(Body::dynamic(), ball(0.1)).is_err());
}

#[test]
fn spinning_bodies_keep_their_energy_and_momentum() {
    let shapes = [
        cuboid(0.02, 0.5, 0.03),
        cuboid(0.5, 0.3, 0.1),
        Collider::new(Shape::capsule(0.2, 0.15).unwrap()),
    ];
    let mut bodies = Vec::new();
    for shape in &shapes {
        for k in 0..8 {
            let spin = Vec3::new((k % 3) as f32 - 1.0, 5.0, (k % 5) as f32 - 2.0) * 1.7;
            let place = Vec3::new(3.0 * bodies.len() as f32, 0.0, 0.0);
            bodies.push((Body::dynamic().position(place).spin(spin), shape.clone()));
        }
    }
    let settings = Settings { gravity: Vec3::ZERO, sleep: None, ..Settings::default() };
    let mut twins = twins(settings, &bodies, &[]);
    // Energy and angular momentum of a body with this turn and spin.
    let measure = |shape: &Collider, turn: Quat, spin: Vec3| {
        let mass = shape.shape.as_parry().mass_properties(1000.0);
        let turn = turn * mass.principal_inertia_local_frame;
        let local = turn.inverse() * spin;
        let momentum = mass.principal_inertia() * local;
        (0.5 * momentum.dot(local), turn * momentum)
    };
    let before: Vec<_> = bodies.iter().map(|(b, s)| measure(s, Quat::IDENTITY, b.spin)).collect();
    twins.go(30.0);
    let states = twins.gpu.read_states();
    for (k, (body, shape)) in bodies.iter().enumerate() {
        let state = &states[twins.gpu_bodies[k].index as usize];
        let on_gpu = measure(shape, Quat::from_array(state.rotation), spin(state));
        let same = twins.cpu.body(twins.cpu_bodies[k]).unwrap();
        let on_cpu = measure(shape, same.pose().rotation, same.spin());
        // The GPU has only single precision. A needle that spins about its
        // length feels that most, as it resists other turns so much more.
        let needle = k < 8 && body.spin.x == 0.0 && body.spin.z == 0.0;
        let limits = [(0.03, if needle { 0.3 } else { 0.015 }), (0.003, 1.0e-4)];
        for ((energy, momentum), limit) in [on_gpu, on_cpu].into_iter().zip(limits) {
            let lost = (energy / before[k].0 - 1.0).abs();
            let off = momentum.distance(before[k].1) / before[k].1.length();
            assert!(lost < limit.0 && off < limit.1, "body {k}: {lost} and {off}, not {limit:?}");
        }
    }
}

#[test]
fn overlapping_pairs_of_every_kind_come_apart() {
    // Each pair is alone. Whatever way they lie in each other, they have to
    // leave, by about the way out that is the shortest. Boxes that start with
    // 0.3 m of overlap leave a bit faster, on the CPU too.
    let shape = |k: u32| match k % 6 {
        0 => cuboid(0.2, 0.3, 0.25),
        1 => ball(0.25),
        2 => Collider::new(Shape::capsule(0.2, 0.15).unwrap()),
        _ => hull(&rubble(k, 6 + k as usize % 26, 0.34)),
    };
    let count = 4000u32;
    let settings = Settings { gravity: Vec3::ZERO, sleep: None, ..Settings::default() };
    let mut world = with(settings, 2 * count);
    let mut pairs = Vec::new();
    for k in 0..count {
        // Boxes, balls and capsules also meet each other.
        let one = if k % 4 == 0 { shape(k / 4 % 3) } else { shape(3 + 6 * k) };
        let shapes = [one, shape(k)];
        let middle = Vec3::new((k % 16) as f32, (k / 16 % 16) as f32, (k / 256) as f32) * 4.0;
        let dice = rubble(k + 70_000, 6, 1.0);
        let turns = [dice[0] + dice[1], dice[2] + dice[3]].map(|v| Quat::from_scaled_axis(2.0 * v));
        let away = dice[4].normalize_or(Vec3::X) * (0.25 + 0.3 * dice[5].x.abs());
        let poses = [middle, middle + away];
        let poses = [0, 1].map(|at| Pose::from_parts(poses[at], turns[at]));
        let bodies = [0, 1].map(|at| {
            let body = Body::dynamic().position(poses[at].translation).rotation(turns[at]);
            world.add(body.mass(10.0), shapes[at].clone()).unwrap()
        });
        pairs.push((shapes, bodies, poses));
    }
    let depth = |shapes: &[Collider; 2], poses: &[Pose; 2]| {
        overlap(&poses[0], &shapes[0].shape, &poses[1], &shapes[1].shape)
    };
    let states = go(&mut world, 1.0);
    let (mut deep, mut stuck, mut far) = (0, Vec::new(), Vec::new());
    for (k, (shapes, bodies, poses)) in pairs.iter().enumerate() {
        let before = depth(shapes, poses);
        let now = bodies.map(|body| world.pose(body, &states[body.index as usize]).unwrap());
        let after = depth(shapes, &now);
        deep += u32::from(before > 0.02);
        if after > 0.012 {
            stuck.push((k, k % 4 == 0, k % 6, before, after));
        }
        let moved =
            (0..2).map(|at| now[at].translation.distance(poses[at].translation)).sum::<f32>();
        if before == 0.0 && moved > 0.05 || moved > 2.5 * before + 0.1 {
            far.push((k, k % 4 == 0, k % 6, before, moved));
        }
    }
    println!(
        "{deep} deep, {} stuck {:?}, {} far {:?}",
        stuck.len(),
        &stuck[..stuck.len().min(9)],
        far.len(),
        &far[..far.len().min(9)]
    );
    assert!(deep > 1000);
    assert!(stuck.is_empty() && far.is_empty());
}

#[test]
fn the_edge_of_a_hull_stops_at_the_ridge_of_a_roof() {
    // Only two edges meet. The faces of the roof are too steep to hold it
    // before it is deep inside.
    let vertices = [
        Vec3::new(-2.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(-2.0, -4.0, 2.0),
        Vec3::new(2.0, -4.0, 2.0),
        Vec3::new(-2.0, -4.0, -2.0),
        Vec3::new(2.0, -4.0, -2.0),
    ];
    let triangles = [[0, 2, 1], [1, 2, 3], [0, 1, 4], [1, 5, 4]];
    let roof = Collider::new(Shape::mesh(vertices.to_vec(), triangles.to_vec()).unwrap());
    let half = Vec3::new(0.2, 0.2, 0.6);
    let corners: Vec<Vec3> = (0..8)
        .map(|k| half * Vec3::new([-1.0, 1.0][k & 1], [-1.0, 1.0][k >> 1 & 1], [-1.0, 1.0][k >> 2]))
        .collect();
    let reach = 0.2 * 2.0f32.sqrt();
    for (shape, turn) in
        [(hull(&corners), 0.0), (hull(&corners), 0.4), (cuboid(0.2, 0.2, 0.6), 0.4)]
    {
        let mut world = weightless(16);
        world.add(Body::fixed(), roof.clone()).unwrap();
        // One of its long edges is the lowest part.
        let pose = Quat::from_rotation_y(turn) * Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let body =
            Body::dynamic().position(Vec3::Y * (reach + 0.2)).rotation(pose).velocity(Vec3::NEG_Y);
        let body = world.add(body, shape).unwrap().index as usize;
        let states = go(&mut world, 1.0);
        let gap = place(&states[body]).y - reach;
        assert!(gap.abs() < 6.0e-3, "turned by {turn}: the gap is {gap}");
        assert!(speed(&states[body]).length() < 0.02, "it still moves");
    }
}

#[test]
fn crossed_edges_of_hulls_stop_each_other() {
    let half = Vec3::new(0.2, 0.2, 0.6);
    let corners: Vec<Vec3> = (0..8)
        .map(|k| half * Vec3::new([-1.0, 1.0][k & 1], [-1.0, 1.0][k >> 1 & 1], [-1.0, 1.0][k >> 2]))
        .collect();
    let solids = [hull(&corners), cuboid(half.x, half.y, half.z)];
    let reach = 0.2 * 2.0f32.sqrt();
    let upright = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
    let mut world = weightless(64);
    let mut falling = Vec::new();
    for k in 0..12usize {
        // Hull on hull, box on hull and hull on box, crossed by several angles
        // and at several places of the edges.
        let [below, above] = [[0, 0], [0, 1], [1, 0]][k % 3];
        let turn = [1.57, 1.0, 0.6, 2.2][k / 3];
        let middle = Vec3::X * (3.0 * k as f32);
        let body = Body::fixed().position(middle).rotation(upright);
        world.add(body, solids[below].clone()).unwrap();
        let along = Vec3::Z * [0.0, 0.3][k % 2];
        let body = Body::dynamic()
            .position(middle + along + Vec3::Y * (2.0 * reach + 0.2))
            .rotation(Quat::from_rotation_y(turn) * upright)
            .velocity(Vec3::NEG_Y);
        falling.push(world.add(body, solids[above].clone()).unwrap());
    }
    let states = go(&mut world, 1.0);
    for (k, body) in falling.iter().enumerate() {
        let state = &states[body.index as usize];
        let gap = place(state).y - 2.0 * reach;
        assert!(gap.abs() < 6.0e-3, "pair {k}: the gap is {gap}");
        assert!(speed(state).length() < 0.02, "pair {k} still moves");
    }
}

#[test]
fn matter_works_in_a_gpu_world_of_its_own() {
    let (device, queue) = pollster::block_on(request_device()).unwrap();
    let pipelines = Arc::new(Pipelines::new(&device));
    pipelines.prepare_matter();
    for kind in 0..3 {
        let capacity = Capacity::bodies(64).with_points(4096);
        let mut world =
            GpuWorld::new(&device, &queue, &pipelines, Settings::default(), capacity).unwrap();
        world.add(Body::fixed(), Collider::new(Shape::half_space(Vec3::Y).unwrap())).unwrap();
        let (center, half) = (Vec3::new(0.0, 0.4, 0.0), Vec3::splat(0.3));
        let fill = |apart| fill_box(center - half, center + half, apart);
        let matter = match kind {
            0 => world.add_grains(Grains::default(), &fill(0.1)).unwrap(),
            1 => world.add_slime(Slime::default(), &fill(0.06)).unwrap(),
            _ => world.add_soft(&Soft::block(center, 2.0 * half, [4; 3]).unwrap()).unwrap(),
        };
        let load = Body::dynamic().position(Vec3::Y);
        let shape = Shape::cuboid(Vec3::splat(0.15)).unwrap();
        let load = world.add(load, Collider::new(shape).density(300.0)).unwrap();
        for _ in 0..240 {
            world.step(1.0 / 60.0).unwrap();
        }
        let points = world.read_points(matter).unwrap();
        let low = points.positions.iter().map(|place| place.y).fold(f32::MAX, f32::min);
        assert!(low > -0.01, "kind {kind} is {low} m in the ground");
        let place = Vec3::from_array(world.read_states()[load.index as usize].center);
        assert!(place.y > 0.1 && place.y < 0.9, "kind {kind}: the load is at {place}");
        let mut push = 0.0;
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
            push += world.read_matter_load(load).unwrap().0.y;
        }
        // The slime may have flowed away from below it.
        let weight = 300.0 * 0.027 * 9.81;
        if place.y > 0.2 {
            assert!((push / weight - 1.0).abs() < 0.05, "kind {kind} carries {push} of {weight}");
        }
    }
}

/// Browsers start more workgroups than there is work for, since they take long
/// to look up how many there are.
#[test]
fn counting_workgroups_on_the_cpu_changes_nothing() {
    let (device, queue, _) = &*GPU;
    let run = |direct: bool| {
        let pipelines = Arc::new(Pipelines::new(device));
        pipelines.set_direct(direct);
        let capacity = Capacity::bodies(1024).with_points(8192);
        let mut world =
            GpuWorld::new(device, queue, &pipelines, Settings::default(), capacity).unwrap();
        floor(&mut world);
        // Enough for a wide color, and joints.
        let bodies: Vec<_> = (0..700u32)
            .map(|k| {
                let place =
                    Vec3::new((k % 10) as f32, 0.6 + (k / 100) as f32, (k / 10 % 10) as f32);
                let spin = Vec3::new((k % 5) as f32, 0.0, (k % 3) as f32);
                world
                    .add(Body::dynamic().position(place).spin(spin), cuboid(0.4, 0.4, 0.4))
                    .unwrap()
            })
            .collect();
        for pair in bodies[..40].chunks_exact(2) {
            let frames = [Vec3::X, -Vec3::X].map(|x| Pose::from_translation(0.5 * x));
            world
                .add_joint(Joint::new(
                    JointKind::Ball { swing: None, twist: None, spring: None },
                    [pair[0], pair[1]],
                    frames,
                ))
                .unwrap();
        }
        let above = Vec3::new(20.0, 0.1, 4.0);
        let sand = Grains { radius: 0.05, ..Grains::default() };
        let matter = [
            world.add_grains(sand, &fill_box(above, above + 1.4, 0.11)).unwrap(),
            world
                .add_slime(
                    Slime { spacing: 0.1, ..Slime::default() },
                    &fill_box(
                        above - 2.0 * Vec3::X,
                        above - Vec3::X + Vec3::new(0.0, 1.0, 1.0),
                        0.1,
                    ),
                )
                .unwrap(),
            world
                .add_soft(&Soft::block(above + 3.0 * Vec3::X, Vec3::ONE, [4; 3]).unwrap())
                .unwrap(),
        ];
        let mut searches = 0;
        for step in 0..240 {
            world.step(STEP).unwrap();
            if step % 8 == 7 {
                world.read_states();
                searches += world.status().0.searches;
            }
        }
        let states = world.read_states();
        let points = matter.map(|matter| world.read_points(matter).unwrap());
        (states, points, *world.status().0, searches)
    };
    let (indirect, direct) = (run(false), run(true));
    assert!(indirect.2.contacts > 700 && indirect.2.lost_contacts == 0, "{:?}", indirect.2);
    // Of the 240 substeps that were looked at, some need a search.
    assert!((10..200).contains(&indirect.3), "{} searches", indirect.3);
    assert_eq!(indirect.3, direct.3);
    assert_eq!(indirect.2, direct.2);
    assert_eq!(indirect.0, direct.0);
    assert!(indirect.1 == direct.1, "the matter differs");
}

/// The place of something that is gone goes to the next, but not the pushes
/// that it felt.
#[test]
fn new_grains_dont_feel_what_old_ones_did() {
    let (device, queue, pipelines) = &*GPU;
    let room = Capacity::bodies(16).with_points(256);
    let mut world = GpuWorld::new(device, queue, pipelines, Settings::default(), room).unwrap();
    floor(&mut world);
    let sand = Grains { radius: 0.05, ..Grains::default() };
    // A pile of ten, with a long way down for the same ones later.
    let tower = |low: f32| (0..10).map(move |k| Vec3::new(0.0, low + 0.1 * k as f32, 0.0));
    let old = world.add_grains(sand, &tower(0.05).collect::<Vec<_>>()).unwrap();
    for _ in 0..20 {
        world.step(STEP).unwrap();
    }
    world.remove_matter(old).unwrap();
    let new = world.add_grains(sand, &tower(20.0).collect::<Vec<_>>()).unwrap();
    for _ in 0..30 {
        world.step(STEP).unwrap();
    }
    let points = world.read_points(new).unwrap();
    for pair in points.velocities.windows(2) {
        assert!(pair[0].distance(pair[1]) < 1.0e-3, "{pair:?}");
    }
}
