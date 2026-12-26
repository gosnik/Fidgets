//! Bodies of the CPU and of the GPU in one world, where news of each other
//! take some steps.
#![cfg(feature = "gpu")]
mod common;
use common::*;

/// A world whose bodies are on the CPU unless they ask for the GPU, and where
/// nobody waits for it.
fn split(settings: Settings, delay: Delay) -> World {
    let mut world = World::new(settings).unwrap();
    let (device, queue, pipelines) = gpu();
    let options = GpuOptions { processor: Processor::Cpu, wait: false, delay };
    world.use_gpu(device, queue, pipelines, options).unwrap();
    world
}

/// How many steps the news take, or as they come if the steps rush by.
type Delay = Option<u32>;
const DELAYS: [Delay; 5] = [Some(1), Some(2), Some(3), Some(4), None];

fn play(world: &mut World, seconds: f32) {
    for _ in 0..(seconds / STEP).round() as usize {
        world.step(STEP).unwrap();
    }
}

fn still(gravity: bool) -> Settings {
    let gravity = if gravity { Settings::default().gravity } else { Vec3::ZERO };
    Settings { gravity, sleep: None, ..Settings::default() }
}

fn momentum(world: &World, bodies: &[BodyHandle]) -> (Vec3, Vec3) {
    let mut sum = (Vec3::ZERO, Vec3::ZERO);
    for &body in bodies {
        let state = world.body(body).unwrap();
        let turn = Mat3::from_quat(state.pose().rotation);
        let push = state.mass() * state.velocity();
        sum.0 += push;
        sum.1 += state.center_of_mass().cross(push)
            + turn * state.inertia() * turn.transpose() * state.spin();
    }
    sum
}

#[test]
fn hits_between_cpu_and_gpu_keep_momentum() {
    for delay in DELAYS {
        for mass in [0.1, 1.0, 10.0] {
            let mut world = split(still(false), delay);
            let a = at(-1.0, 0.0, 0.0).velocity(Vec3::new(3.0, 0.0, 0.0)).home(Home::Gpu);
            let a = add(&mut world, a.mass(1.0), cuboid(0.2, 0.2, 0.2).friction(0.3));
            let b = at(0.5, 0.15, 0.1).home(Home::Cpu).mass(mass);
            let b = add(&mut world, b, cuboid(0.2, 0.2, 0.2).friction(0.3));
            let before = momentum(&world, &[a, b]);
            play(&mut world, 1.0);
            assert!(world.is_on_gpu(a) && !world.is_on_gpu(b));
            let after = momentum(&world, &[a, b]);
            let hit = velocity(&world, b).length();
            assert!(hit > 0.2, "{delay:?}, {mass} kg: they missed each other");
            let off = (after.0 - before.0).length() / before.0.length();
            assert!(off < 0.01, "{delay:?}, {mass} kg: {before:?} became {after:?}");
            let off = (after.1 - before.1).length() / before.0.length();
            assert!(off < 0.03, "{delay:?}, {mass} kg: {before:?} became {after:?}");
            // They don't fly on through each other, or gain energy.
            let energy = 0.5 * velocity(&world, a).length_squared() + 0.5 * mass * hit * hit;
            assert!(energy < 1.02 * 4.5, "{delay:?}, {mass} kg: {energy} J");
            // Their common center went on as if nothing had happened: no way
            // got lost while the news were under way.
            let late = world.gpu_info().unwrap().delay as f32 * STEP;
            let now = position(&world, a) + late * velocity(&world, a);
            let center = |a: Vec3, b: Vec3| (a + mass * b) / (1.0 + mass);
            let start = center(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.5, 0.15, 0.1));
            let wanted = start + Vec3::X * 3.0 / (1.0 + mass);
            let off = center(now, position(&world, b)).distance(wanted);
            assert!(off < 0.003, "{delay:?}, {mass} kg: the center is {off} m off");
        }
    }
}

#[test]
fn a_stack_of_both_stands() {
    for delay in DELAYS {
        for first in [Home::Cpu, Home::Gpu] {
            let mut world = split(still(true), delay);
            ground(&mut world);
            let mut boxes = Vec::new();
            for k in 0..6 {
                let on_cpu = (k % 2 == 0) == (first == Home::Cpu);
                let home = if on_cpu { Home::Cpu } else { Home::Gpu };
                let place = at(0.0, 0.2 + 0.4 * k as f32, 0.0).home(home);
                boxes.push(add(&mut world, place, cuboid(0.2, 0.2, 0.2)));
            }
            play(&mut world, 4.0);
            let mut worst = (0.0f32, 0.0f32);
            for _ in 0..60 {
                world.step(STEP).unwrap();
                for (k, &body) in boxes.iter().enumerate() {
                    let off = position(&world, body) - Vec3::new(0.0, 0.2 + 0.4 * k as f32, 0.0);
                    worst.0 = worst.0.max(off.length());
                    worst.1 = worst.1.max(velocity(&world, body).length());
                }
            }
            let info = world.gpu_info().unwrap();
            assert!(worst.0 < 0.03, "{delay:?} {first:?}: a box is off by {} m", worst.0);
            assert!(worst.1 < 0.05, "{delay:?} {first:?}: a box moves at {} m/s", worst.1);
            assert_eq!(info.missed, 0);
            if let Some(delay) = delay {
                assert_eq!((info.delay, info.longest_delay), (delay.into(), delay.into()));
            }
        }
    }
}

#[test]
fn heavy_things_rest_on_light_ones_of_the_other_side() {
    for delay in DELAYS {
        for (below, above) in [(Home::Cpu, Home::Gpu), (Home::Gpu, Home::Cpu)] {
            for ratio in [0.1, 1.0, 10.0, 100.0] {
                let mut world = split(still(true), delay);
                ground(&mut world);
                let low = at(0.0, 0.2, 0.0).home(below).mass(1.0);
                let low = add(&mut world, low, cuboid(0.2, 0.2, 0.2));
                let high = at(0.0, 0.7, 0.0).home(above).mass(ratio);
                let high = add(&mut world, high, cuboid(0.2, 0.2, 0.2));
                play(&mut world, 3.0);
                let what = format!("{delay:?}, {ratio} kg of {above:?}");
                let places = [position(&world, low), position(&world, high)];
                let speeds = [velocity(&world, low).length(), velocity(&world, high).length()];
                assert!((places[0].y - 0.2).abs() < 0.02, "{what}: below at {}", places[0]);
                assert!((places[1].y - 0.6).abs() < 0.02, "{what}: above at {}", places[1]);
                // The CPU doesn't know the load that presses its box into the
                // ground, and lifts it a little in each step.
                assert!(speeds[0].max(speeds[1]) < 0.15, "{what}: {speeds:?}");
            }
        }
    }
}

#[test]
fn a_box_of_the_cpu_lies_on_a_sleeping_pile_and_wakes_it() {
    // Whether the GPU has anything left to do afterwards.
    for (delay, alone) in DELAYS.into_iter().flat_map(|delay| [(delay, true), (delay, false)]) {
        let mut world = split(Settings::default(), delay);
        ground(&mut world);
        if !alone {
            add(&mut world, at(5.0, 0.2, 0.0).home(Home::Gpu), cuboid(0.2, 0.2, 0.2));
        }
        let low = at(0.0, 0.2, 0.0).home(Home::Gpu);
        let low = add(&mut world, low, cuboid(0.2, 0.2, 0.2));
        let high = at(0.0, 0.65, 0.0).home(Home::Cpu);
        let high = add(&mut world, high, cuboid(0.2, 0.2, 0.2));
        let asleep = |world: &World| [low, high].map(|b| world.body(b).unwrap().is_sleeping());
        let mut waited = 0;
        while asleep(&world) != [true; 2] {
            world.step(STEP).unwrap();
            waited += 1;
            assert!(waited < 300, "{delay:?}: they stay awake: {:?}", asleep(&world));
        }
        let rest = position(&world, high);
        play(&mut world, 2.0);
        assert_eq!(asleep(&world), [true; 2], "{delay:?}: they woke for nothing");
        assert!(position(&world, high).distance(rest) < 1.0e-3);
        // What is below goes.
        world.remove_body(low).unwrap();
        play(&mut world, 1.5);
        let fell = position(&world, high);
        assert!((fell.y - 0.2).abs() < 0.03, "{delay:?}, {alone}: it hangs at {fell}");
    }
}

#[test]
fn what_nothing_of_the_gpu_touches_moves_as_without_it() {
    // To the last bit.
    let build = |mut world: World| {
        ground(&mut world);
        let mut boxes = Vec::new();
        for k in 0..5 {
            let place = at(0.05 * k as f32, 0.3 + 0.5 * k as f32, 0.0).home(Home::Cpu);
            boxes.push(add(&mut world, place, cuboid(0.2, 0.2, 0.2)));
        }
        for k in 0..20 {
            let place = at(6.0 + 0.1 * k as f32, 0.3 + 0.5 * k as f32, 0.0).home(Home::Gpu);
            add(&mut world, place, cuboid(0.2, 0.2, 0.2));
        }
        (world, boxes)
    };
    let (mut a, boxes) = build(World::new(Settings::default()).unwrap());
    let (mut b, _) = build(split(Settings::default(), Some(2)));
    for _ in 0..200 {
        a.step(STEP).unwrap();
        b.step(STEP).unwrap();
        for &body in &boxes {
            let [a, b] = [&a, &b].map(|world| world.body(body).unwrap());
            assert_eq!((a.pose(), a.velocity(), a.spin()), (b.pose(), b.velocity(), b.spin()));
        }
    }
    assert_eq!(b.gpu_info().unwrap().bodies, 20);
}

#[test]
fn a_fixed_delay_makes_runs_repeat() {
    let run = || {
        let mut world = split(Settings::default(), Some(2));
        ground(&mut world);
        let mut bodies = Vec::new();
        for k in 0..24 {
            let home = if k % 3 == 0 { Home::Cpu } else { Home::Gpu };
            let place = at(0.13 * (k % 5) as f32, 0.3 + 0.45 * k as f32, 0.09 * (k % 4) as f32);
            bodies.push(add(&mut world, place.home(home), cuboid(0.2, 0.2, 0.2)));
        }
        play(&mut world, 3.0);
        bodies.iter().map(|&body| world.body(body).unwrap().pose()).collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn a_door_of_the_cpu_is_pushed_open_by_the_gpu_and_holds_a_load() {
    for delay in DELAYS {
        // About the vertical axis.
        let mut world = split(still(false), delay);
        let post = add(&mut world, Body::fixed(), cuboid(0.05, 1.0, 0.05));
        let door = at(0.6, 0.0, 0.0).home(Home::Cpu).mass(20.0);
        let door = add(&mut world, door, cuboid(0.5, 1.0, 0.03));
        let turn = Quat::from_rotation_arc(Vec3::X, Vec3::Y);
        let frames =
            [Pose::from_parts(Vec3::ZERO, turn), Pose::from_parts(Vec3::new(-0.6, 0.0, 0.0), turn)];
        let kind = JointKind::Hinge { limits: None, motor: None };
        world.add_joint(Joint::new(kind, [post, door], frames)).unwrap();
        let push = at(1.0, 0.0, -1.0).home(Home::Gpu).mass(5.0).velocity(Vec3::new(0.0, 0.0, 4.0));
        let push = add(&mut world, push, ball(0.1).friction(0.0));
        play(&mut world, 1.0);
        // The door turns about the post: so does its share of the momentum.
        let state = world.body(door).unwrap();
        let about = |r: Vec3, p: Vec3| r.cross(p).y;
        let inertia = 20.0 * (0.25 + 0.0009) / 3.0;
        let turn =
            about(position(&world, door), 20.0 * velocity(&world, door)) + inertia * state.spin().y;
        let rest = about(position(&world, push), 5.0 * velocity(&world, push));
        let before = about(Vec3::new(1.0, 0.0, -1.0), Vec3::new(0.0, 0.0, 20.0));
        assert!(state.spin().y.abs() > 0.3, "{delay:?}: the door stands still");
        assert!(
            (turn + rest - before).abs() < 0.03 * before.abs(),
            "{delay:?}: {before} became {turn} + {rest}"
        );
        let off = (position(&world, door).length() - 0.6).abs();
        assert!(off < 0.01, "{delay:?}: the door hangs {off} m off");
    }
}

#[test]
fn a_shelf_on_chains_of_the_cpu_carries_boxes_of_the_gpu() {
    for delay in DELAYS {
        let mut world = split(still(true), delay);
        let top = add(
            &mut world,
            Body::fixed().position(Vec3::new(0.0, 3.0, 0.0)),
            cuboid(1.0, 0.1, 1.0),
        );
        let shelf = at(0.0, 2.0, 0.0).home(Home::Cpu).mass(5.0);
        let shelf = add(&mut world, shelf, cuboid(0.8, 0.05, 0.8));
        for (x, z) in [(-0.8, -0.8), (-0.8, 0.8), (0.8, -0.8), (0.8, 0.8)] {
            let frames = [Vec3::new(x, -0.1, z), Vec3::new(x, 0.05, z)].map(Pose::from_translation);
            let kind = JointKind::Distance { limits: [0.0, 0.85], spring: None };
            world.add_joint(Joint::new(kind, [top, shelf], frames)).unwrap();
        }
        let boxes: Vec<_> = (0..4)
            .map(|k| {
                let place = at(0.3 * (k % 2) as f32, 2.2 + 0.31 * k as f32, 0.1).home(Home::Gpu);
                add(&mut world, place.mass(20.0), cuboid(0.15, 0.15, 0.15))
            })
            .collect();
        play(&mut world, 5.0);
        let place = position(&world, shelf);
        assert!((place.y - 2.0).abs() < 0.05, "{delay:?}: the shelf is at {place}");
        assert!(
            velocity(&world, shelf).length() < 0.3,
            "{delay:?}: the shelf swings at {}",
            velocity(&world, shelf)
        );
        for body in boxes {
            assert!(
                position(&world, body).y > 2.0,
                "{delay:?}: a box is at {}",
                position(&world, body)
            );
        }
    }
}

#[test]
fn locked_axes_stay_locked_against_the_gpu() {
    for delay in DELAYS {
        let mut world = split(still(false), delay);
        let body = Body::dynamic().lock_turning([true; 3]).lock_movement([false, true, true]);
        // It can't live there, and nobody has to know.
        let body = add(&mut world, body.home(Home::Gpu).mass(1.0), cuboid(0.2, 0.2, 0.2));
        let push = at(-1.0, 0.1, 0.05).home(Home::Gpu).velocity(Vec3::new(3.0, 0.3, 0.0));
        let push = add(&mut world, push.mass(1.0), ball(0.1).friction(0.5));
        play(&mut world, 1.0);
        assert!(!world.is_on_gpu(body) && world.is_on_gpu(push));
        let state = world.body(body).unwrap();
        // Both go on together. If the box could turn it would get away faster.
        let speed = state.velocity().x;
        assert!((speed - 1.5).abs() < 0.03, "{delay:?}: {speed}");
        let sum = state.velocity().x + velocity(&world, push).x;
        assert!((sum - 3.0).abs() < 0.02, "{delay:?}: {sum}");
        let off = position(&world, body);
        assert!((off.y, off.z) == (0.0, 0.0), "{delay:?}: {off}");
        assert_eq!((state.spin(), state.pose().rotation), (Vec3::ZERO, Quat::IDENTITY));
    }
}

#[test]
fn a_box_of_the_cpu_lies_on_sand_of_the_gpu() {
    for delay in [Some(1), Some(3)] {
        let mut world = split(still(true), delay);
        ground(&mut world);
        for (x, z) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
            let half =
                Vec3::new(if x == 0.0 { 1.0 } else { 0.1 }, 0.5, if z == 0.0 { 1.0 } else { 0.1 });
            let wall = Body::fixed().position(Vec3::new(0.8 * x, 0.5, 0.8 * z));
            add(&mut world, wall, cuboid(half.x, half.y, half.z));
        }
        let sand = fill_box(Vec3::new(-0.6, 0.05, -0.6), Vec3::new(0.6, 0.4, 0.6), 0.105);
        world.add_grains(Grains::default(), &sand).unwrap();
        // Something else has to be there for matter to be on the GPU.
        world.set_processor(Processor::Gpu);
        let load = at(0.0, 0.8, 0.0).home(Home::Cpu);
        let load = add(&mut world, load, cuboid(0.25, 0.25, 0.25).density(400.0));
        play(&mut world, 4.0);
        assert_eq!(world.gpu_info().unwrap().matter, 1);
        assert!(!world.is_on_gpu(load));
        let place = position(&world, load);
        assert!(place.y > 0.45 && place.y < 0.75, "{delay:?}: it is at {place}");
        let moves = velocity(&world, load).length();
        assert!(moves < 0.1, "{delay:?}: it moves at {moves} m/s");
    }
}

#[test]
fn matter_that_is_on_the_gpu_can_be_pinned_later() {
    let mut world = split(still(true), Some(2));
    world.set_processor(Processor::Gpu);
    let soft = Soft::block(Vec3::Y, Vec3::new(1.0, 0.2, 1.0), [12, 2, 12]).unwrap();
    let matter = world.add_soft(&soft).unwrap();
    play(&mut world, 0.05);
    assert_eq!(world.gpu_info().unwrap().matter, 1);
    // Many more pins than there was room for.
    for (point, node) in soft.nodes.iter().enumerate() {
        world.pin_point(matter, point, None, *node).unwrap();
    }
    play(&mut world, 1.0);
    let info = world.gpu_info().unwrap();
    assert!(info.matter == 1 && info.refused.is_none(), "refused: {:?}", info.refused);
    let places = world.points(matter).unwrap().positions;
    let fell = places.iter().zip(&soft.nodes).map(|(at, node)| at.distance(*node));
    assert!(fell.fold(0.0, f32::max) < 0.02);
}

#[test]
fn what_the_gpu_cant_do_stays_on_the_cpu_and_says_why() {
    let mut world = split(Settings::default(), None);
    world.set_processor(Processor::Gpu);
    ground(&mut world);
    let plain = add(&mut world, at(0.0, 0.2, 0.0), cuboid(0.2, 0.2, 0.2));
    let wheel =
        add(&mut world, at(2.0, 0.2, 0.0), Collider::new(Shape::cylinder(0.2, 0.3).unwrap()));
    let locked = at(4.0, 0.2, 0.0).lock_turning([true, false, true]);
    let locked = add(&mut world, locked, cuboid(0.2, 0.2, 0.2));
    // What is joined moves in one place.
    let cart = add(&mut world, at(2.0, 1.0, 0.0), cuboid(0.2, 0.2, 0.2));
    let kind = JointKind::Ball { swing: None, twist: None, spring: None };
    let frames = [
        Pose::from_translation(Vec3::new(0.0, -0.4, 0.0)),
        Pose::from_translation(Vec3::new(0.0, 0.4, 0.0)),
    ];
    let joint = world.add_joint(Joint::new(kind, [cart, wheel], frames)).unwrap();
    let chosen = add(&mut world, at(6.0, 0.2, 0.0).home(Home::Cpu), cuboid(0.2, 0.2, 0.2));
    play(&mut world, 0.2);
    let on_gpu =
        |world: &World| [plain, wheel, locked, cart, chosen].map(|body| world.is_on_gpu(body));
    assert_eq!(on_gpu(&world), [true, false, false, false, false]);
    let why = |body| world.why_on_cpu(body).unwrap_or("");
    assert!(why(wheel).contains("shape") && why(locked).contains("locked"));
    assert!(why(cart).contains("joined") && why(plain).is_empty() && why(chosen).is_empty());
    // Free of the wheel, the cart goes.
    world.remove_joint(joint).unwrap();
    play(&mut world, 0.1);
    assert_eq!(on_gpu(&world), [true, false, false, true, false]);
    // A mesh that is carried around is more than the GPU can do at all.
    let mesh = Shape::mesh(vec![Vec3::ZERO, Vec3::Z, Vec3::X], vec![[0, 1, 2]]).unwrap();
    let lift = Body::kinematic().position(Vec3::new(9.0, 3.0, 0.0));
    let lift = add(&mut world, lift, Collider::new(mesh));
    play(&mut world, 0.1);
    assert_eq!(on_gpu(&world), [false; 5]);
    assert!(world.gpu_info().unwrap().refused.is_some_and(|why| why.contains("mesh")));
    assert!(world.why_on_cpu(plain).is_some_and(|why| why.contains("mesh")));
    // Everything goes on, and can be sent back.
    play(&mut world, 1.0);
    assert!((position(&world, plain).y - 0.2).abs() < 0.01);
    world.remove_body(lift).unwrap();
    world.set_processor(Processor::Gpu);
    play(&mut world, 0.1);
    assert_eq!(on_gpu(&world), [true, false, false, true, false]);
    // Without a GPU.
    let mut world = World::new(Settings::default()).unwrap();
    let body = add(&mut world, at(0.0, 0.0, 0.0).home(Home::Gpu), cuboid(0.2, 0.2, 0.2));
    play(&mut world, 0.1);
    assert!(velocity(&world, body).y < -0.5);
    assert!(world.why_on_cpu(body).is_some_and(|why| why.contains("no GPU")));
}

#[test]
fn bodies_with_their_mass_aside_keep_their_course() {
    for delay in DELAYS {
        let mut world = split(still(false), delay);
        let start = at(0.0, 0.0, 0.0).velocity(Vec3::X).spin(Vec3::new(0.0, 3.0, 0.0));
        let body = add(&mut world, start, cuboid(0.2, 0.2, 0.2));
        let aside = cuboid(0.2, 0.2, 0.2).pose(Pose::translation(1.0, 0.0, 0.0));
        world.add_collider(body, aside).unwrap();
        // The origin moves along X, so the center half a meter away also turns.
        let speed = Vec3::new(1.0, 0.0, -1.5);
        assert!(velocity(&world, body).distance(speed) < 1.0e-5);
        let mut place = Vec3::new(0.5, 0.0, 0.0);
        for home in [Home::Gpu, Home::Cpu, Home::Effect, Home::Cpu] {
            world.set_home(body, home).unwrap();
            play(&mut world, 0.25);
            place += 0.25 * speed;
            if home == Home::Effect {
                continue;
            }
            let info = world.gpu_info().unwrap();
            let late = if home == Home::Cpu { 0.0 } else { info.delay as f32 * STEP };
            let state = world.body(body).unwrap();
            assert!(state.velocity().distance(speed) < 1.0e-3, "{home:?} {}", state.velocity());
            let off = state.center_of_mass().distance(place - late * speed);
            assert!(
                off < 2.0e-3,
                "{home:?}: off by {off} m, {} {} {place} {late}",
                state.center_of_mass(),
                state.pose().translation
            );
        }
    }
}

#[test]
fn bodies_move_house_in_flight() {
    // Nothing jumps, and no speed is lost, each way and with a joint.
    for delay in DELAYS {
        let mut world = split(still(false), delay);
        let start = Vec3::new(3.0, 1.0, -2.0);
        let free = at(0.0, 0.0, 0.0).velocity(start).spin(Vec3::new(1.0, 2.0, 3.0));
        let free = add(&mut world, free, cuboid(0.2, 0.2, 0.2));
        let post = add(
            &mut world,
            Body::fixed().position(Vec3::new(0.0, 5.0, 0.0)),
            cuboid(0.1, 0.1, 0.1),
        );
        let arm =
            at(1.0, 5.0, 0.0).velocity(Vec3::new(0.0, 0.0, -2.0)).spin(Vec3::new(0.0, 2.0, 0.0));
        let arm = add(&mut world, arm, cuboid(0.1, 0.1, 0.1));
        let turn = Quat::from_rotation_arc(Vec3::X, Vec3::Y);
        let frames =
            [Pose::from_parts(Vec3::ZERO, turn), Pose::from_parts(Vec3::new(-1.0, 0.0, 0.0), turn)];
        let kind = JointKind::Hinge { limits: None, motor: None };
        let joint = world.add_joint(Joint::new(kind, [post, arm], frames)).unwrap();
        let (mut time, mut speed, mut place) = (0.0, start, Vec3::ZERO);
        for home in [Home::Gpu, Home::Cpu, Home::Gpu, Home::Cpu, Home::Effect, Home::Cpu] {
            // A push just before it goes isn't forgotten.
            let push = Vec3::new(0.0, 0.0, 20.0);
            world.apply_impulse(free, push, position(&world, free)).unwrap();
            speed += push / world.body(free).unwrap().mass();
            world.set_home(free, home).unwrap();
            world.set_home(arm, home).unwrap();
            play(&mut world, 0.5);
            time += 0.5;
            place += 0.5 * speed;
            assert_eq!(world.is_on_gpu(free), home != Home::Cpu);
            if home == Home::Effect {
                continue;
            }
            // Bodies of the GPU are seen where they were.
            let late = world.gpu_info().unwrap().delay as f32 * STEP;
            let late = if home == Home::Cpu { 0.0 } else { late };
            let off = position(&world, free).distance(place - late * speed);
            assert!(off < 2.0e-3, "{delay:?} {home:?} at {time}: off by {off} m");
            assert!(velocity(&world, free).distance(speed) < 1.0e-3);
            let angle = world.joint_position(joint).unwrap();
            assert!(
                (angle - 2.0 * (time - late)).abs() < 0.02,
                "{delay:?} {home:?} at {time}: the arm is at {angle}"
            );
            let spin = world.body(arm).unwrap().spin().y;
            assert!(
                (spin - 2.0).abs() < 0.01,
                "{delay:?} {home:?} at {time}: the arm turns at {spin}"
            );
        }
    }
}

#[test]
fn the_faster_processor_is_found() {
    let build = |side: usize| {
        let mut world = split(Settings { sleep: None, ..Settings::default() }, None);
        world.set_processor(Processor::Auto);
        ground(&mut world);
        for k in 0..side * side * side {
            let [x, y, z] = [k % side, k / (side * side), k / side % side].map(|at| at as f32);
            add(&mut world, at(0.42 * x, 0.2 + 0.41 * y, 0.42 * z), cuboid(0.2, 0.2, 0.2));
        }
        for _ in 0..80 {
            world.step(STEP).unwrap();
        }
        *world.gpu_info().unwrap()
    };
    // A few bodies aren't worth a try.
    let few = build(4);
    assert_eq!((few.bodies, few.compared), (0, None));
    let many = build(22);
    let [cpu, gpu] = many.compared.expect("a comparison");
    println!("10,648 boxes: {cpu} ms on the CPU, {gpu} ms on the GPU");
    assert_eq!(many.bodies > 0, gpu < 0.8 * cpu, "{many:?}");
}

#[test]
fn a_ball_on_a_rail_takes_a_slanted_hit() {
    // It only gives way along the rail, and so gets a larger push.
    for delay in DELAYS {
        let mut world = split(still(false), delay);
        let rail = Body::dynamic().lock_movement([false, true, true]).mass(1.0);
        let rail = add(&mut world, rail.home(Home::Cpu), ball(0.2).friction(0.0));
        let normal = Vec3::new(0.6, 0.8, 0.0);
        let push = Vec3::new(3.0, 4.0, 0.0);
        let hit = Body::dynamic().position(-0.4 * normal - 0.5 * push).velocity(push);
        let hit = add(&mut world, hit.home(Home::Gpu).mass(1.0), ball(0.2).friction(0.0));
        play(&mut world, 1.0);
        let impulse = 5.0 / (1.0 + 0.6 * 0.6);
        let found = [velocity(&world, rail), velocity(&world, hit)];
        let wanted = [Vec3::new(0.6 * impulse, 0.0, 0.0), push - impulse * normal];
        for (found, wanted) in found.into_iter().zip(wanted) {
            assert!(found.distance(wanted) < 0.05, "{delay:?}: {found}, wanted {wanted}");
        }
    }
}

#[test]
fn a_hit_goes_through_a_row_of_cpu_bodies() {
    // The last ones never touch anything of the GPU.
    for delay in DELAYS {
        let mut world = split(still(false), delay);
        let row: Vec<_> = (0..5)
            .map(|k| {
                let place = at(0.4 * k as f32, 0.0, 0.0).home(Home::Cpu).mass(1.0);
                add(&mut world, place, cuboid(0.2, 0.2, 0.2))
            })
            .collect();
        let hit = at(-1.0, 0.0, 0.0).velocity(Vec3::new(6.0, 0.0, 0.0));
        let hit = add(&mut world, hit.home(Home::Gpu).mass(1.0), cuboid(0.2, 0.2, 0.2));
        play(&mut world, 1.5);
        let speeds: Vec<f32> = row.iter().map(|&body| velocity(&world, body).x).collect();
        let sum = speeds.iter().sum::<f32>() + velocity(&world, hit).x;
        assert!((sum - 6.0).abs() < 0.06, "{delay:?}: {sum} of 6 N s are left: {speeds:?}");
        assert!(speeds[4] > 0.8, "{delay:?}: {speeds:?}");
    }
}

#[test]
fn cpu_bodies_share_momentum_with_matter_of_the_gpu() {
    let half = Vec3::splat(0.3);
    for kind in 0..3 {
        for delay in [Some(1), Some(4), None] {
            let mut world = split(still(false), delay);
            world.set_processor(Processor::Gpu);
            let (matter, mass) = match kind {
                0 => {
                    let places = fill_box(-half, half, 0.101);
                    let mass = 1600.0 * 4.0 / 3.0 * std::f32::consts::PI * 0.05f32.powi(3);
                    (world.add_grains(Grains::default(), &places), vec![mass; places.len()])
                }
                1 => {
                    let slime = Slime::default();
                    let places = fill_box(-half, half, slime.spacing);
                    let mass = slime.density * slime.spacing.powi(3);
                    (world.add_slime(slime, &places), vec![mass; places.len()])
                }
                _ => {
                    let soft = Soft::block(Vec3::ZERO, 2.0 * half, [4; 3]).unwrap();
                    let mut masses = vec![0.0; soft.nodes.len()];
                    for part in &soft.tetrahedra {
                        let [a, b, c, d] = part.map(|node| soft.nodes[node as usize]);
                        let volume = (b - a).cross(c - a).dot(d - a) / 6.0;
                        let share = 0.25 * volume * soft.density;
                        part.iter().for_each(|&node| masses[node as usize] += share);
                    }
                    (world.add_soft(&soft), masses)
                }
            };
            let matter = matter.unwrap();
            let start = at(-1.0, 0.1, 0.05).velocity(Vec3::new(4.0, 0.0, 0.0)).home(Home::Cpu);
            let hit = add(&mut world, start, ball(0.25).density(2000.0));
            let before = momentum(&world, &[hit]).0;
            play(&mut world, 1.0);
            assert!(world.gpu_info().unwrap().matter == 1 && !world.is_on_gpu(hit));
            assert_eq!(world.gpu_info().unwrap().missed, 0);
            // Nothing is late any more, and everything is where it was.
            world.leave_gpu();
            assert!(velocity(&world, hit).x < 3.6, "{kind}, {delay:?}: it was not hit");
            let points = world.points(matter).unwrap();
            let theirs: Vec3 = points.velocities.iter().zip(&mass).map(|(v, m)| *v * *m).sum();
            let after = momentum(&world, &[hit]).0 + theirs;
            let off = after.distance(before) / before.length();
            assert!(off < 0.01, "{kind}, {delay:?}: {before} became {after}");
        }
    }
}

#[test]
fn effects_move_unseen_and_come_back() {
    let mut world = split(still(true), None);
    ground(&mut world);
    let start = |k: usize| {
        let [x, y, z] = [k % 40, k / 1600, k / 40 % 40].map(|at| at as f32);
        Vec3::new(0.5 * x, 1.0 + 0.5 * y, 0.5 * z)
    };
    let mut boxes = Vec::new();
    // The room for them on the GPU has to grow twice.
    for count in [10, 1500, 4000] {
        for k in boxes.len()..count {
            let body = Body::dynamic().position(start(k)).home(Home::Effect);
            boxes.push(add(&mut world, body, cuboid(0.2, 0.2, 0.2)));
        }
        play(&mut world, 0.1);
    }
    // Two that hang together, far from the others.
    let pair = [0.0, 0.6].map(|x| {
        let body = at(-5.0 + x, 3.0, 0.0).home(Home::Effect);
        add(&mut world, body, cuboid(0.2, 0.2, 0.2))
    });
    let frames = [0.3, -0.3].map(|x| Pose::from_translation(Vec3::new(x, 0.0, 0.0)));
    let weld = JointKind::Weld { linear: None, angular: None };
    world.add_joint(Joint::new(weld, pair, frames)).unwrap();
    world.apply_impulse(pair[0], 100.0 * Vec3::Z, Vec3::new(-5.0, 3.0, 0.0)).unwrap();
    play(&mut world, 1.5);
    let info = *world.gpu_info().unwrap();
    assert_eq!((info.bodies, info.refused), (4002, None));
    for (k, &body) in boxes.iter().enumerate() {
        assert_eq!(position(&world, body), start(k), "the CPU heard of an effect");
    }
    let ray = |world: &World| {
        let [from, down] = [Vec3::new(0.0, 9.0, 0.0), Vec3::NEG_Y];
        world.cast_ray(from, down, 20.0, &QueryFilter::default()).unwrap().unwrap().distance
    };
    assert!((ray(&world) - 9.0).abs() < 1.0e-3, "a ray hit an effect");
    world.leave_gpu();
    // They lie in three layers now, and rays hit them.
    for (k, &body) in boxes.iter().enumerate() {
        let layer = 0.2 + 0.4 * (k / 1600) as f32;
        let found = position(&world, body);
        assert!((found.y - layer).abs() < 0.005, "box {k} is at {found}, not {layer} high");
        // They land at 4 m/s and slide a little, on the CPU as well.
        let aside = (found - start(k)).with_y(0.0).length();
        assert!(aside < 0.1, "box {k} is {aside} m off");
    }
    assert!((ray(&world) - 7.8).abs() < 0.02, "{}", ray(&world));
    let [a, b] = pair.map(|body| position(&world, body));
    assert!((a.distance(b) - 0.6).abs() < 0.01, "{a} and {b} are joined");
    assert!(a.z.max(b.z) > 0.2, "the push had no effect: {a}, {b}");
    // The CPU goes on with them at rest.
    play(&mut world, 0.5);
    let fastest = boxes.iter().map(|&body| velocity(&world, body).length()).fold(0.0, f32::max);
    assert!(fastest < 0.05, "one moves at {fastest} m/s");
}
