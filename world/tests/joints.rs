//! Joints hold what they promise, compared with what mechanics predicts.
mod common;
use common::*;
use std::f32::consts::PI;

const BALL: JointKind = JointKind::Ball { swing: None, twist: None, spring: None };
const HINGE: JointKind = JointKind::Hinge { limits: None, motor: None };
const RIGID: JointKind = JointKind::Weld { linear: None, angular: None };

fn frame(x: f32, y: f32, z: f32) -> Pose {
    Pose::from_translation(Vec3::new(x, y, z))
}

/// A frame whose axis points along Z.
fn along_z(x: f32, y: f32, z: f32) -> Pose {
    Pose::from_parts(Vec3::new(x, y, z), Quat::from_rotation_y(-PI / 2.0))
}

fn join(
    world: &mut World,
    kind: JointKind,
    bodies: [BodyHandle; 2],
    frames: [Pose; 2],
) -> JointHandle {
    world.add_joint(Joint::new(kind, bodies, frames)).unwrap()
}

/// The largest distance between anchors.
fn gap(world: &World) -> f32 {
    let gaps = world.joints().map(|(_, joint)| {
        let [a, b] = [0, 1].map(|side| {
            world.body(joint.bodies[side]).unwrap().pose() * joint.frames[side].translation
        });
        a.distance(b)
    });
    gaps.fold(0.0, f32::max)
}

/// Links of 1 kg and 0.4 m, and a load at the end. Starts level.
fn chain(world: &mut World, links: usize, load: f32) -> BodyHandle {
    let hook = world.add_body(Body::fixed()).unwrap();
    let mut last = (hook, frame(0.0, 0.0, 0.0));
    for k in 0..links {
        let link =
            add(world, at(0.2 + 0.4 * k as f32, 0.0, 0.0).mass(1.0), cuboid(0.18, 0.05, 0.05));
        join(world, BALL, [last.0, link], [last.1, frame(-0.2, 0.0, 0.0)]);
        last = (link, frame(0.2, 0.0, 0.0));
    }
    let weight = add(world, at(0.4 * links as f32 + 0.3, 0.0, 0.0).mass(load), ball(0.3));
    join(world, BALL, [last.0, weight], [last.1, frame(-0.3, 0.0, 0.0)]);
    weight
}

#[test]
fn a_pendulum_swings_with_the_predicted_period() {
    let mut world = world();
    let hook = world.add_body(Body::fixed()).unwrap();
    // A small, heavy bob on a massless arm, 5 degrees from below.
    let angle = 5.0f32.to_radians();
    let place = 2.0 * Vec3::new(angle.sin(), -angle.cos(), 0.0);
    let bob = add(&mut world, Body::dynamic().position(place), ball(0.05));
    let anchor = -place;
    join(&mut world, BALL, [hook, bob], [Pose::IDENTITY, Pose::from_translation(anchor)]);
    let mut crossings = Vec::new();
    let mut last = place.x;
    let mut widest = 0.0f32;
    for step in 0..900 {
        world.step(STEP).unwrap();
        let x = position(&world, bob).x;
        if last > 0.0 && x <= 0.0 {
            crossings.push((step as f32 + last / (last - x)) * STEP);
        }
        if step > 700 {
            widest = widest.max(x);
        }
        last = x;
    }
    let period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f32;
    let expected = 2.0
        * PI
        * ((2.0 + 0.4 * 0.05 * 0.05 / 2.0) / 9.81f32).sqrt()
        * (1.0 + angle * angle / 16.0);
    close(period, expected, 0.01);
    assert!(widest > 0.9 * place.x, "the swing faded to {}", widest / place.x);
    assert!(gap(&world) < 1.0e-3);
}

#[test]
fn a_chain_carries_100_times_its_link() {
    let mut world = world();
    let weight = chain(&mut world, 20, 100.0);
    let mut widest = 0.0f32;
    for _ in 0..1200 {
        world.step(STEP).unwrap();
        widest = widest.max(gap(&world));
    }
    assert!(widest < 0.05, "a joint opened by {widest} m");
    let state = world.body(weight).unwrap();
    assert!(state.pose().translation.y > -8.6 && state.velocity().length() < 12.0);
}

#[test]
fn hinges_hold_a_door_against_its_weight() {
    let mut world = world();
    let post = world.add_body(Body::fixed()).unwrap();
    let door = add(
        &mut world,
        at(0.5, 0.0, 0.0).spin(Vec3::new(0.0, 2.0, 0.0)).velocity(Vec3::new(0.0, 0.0, -1.0)),
        cuboid(0.5, 1.0, 0.03),
    );
    let up = |x: f32| Pose::from_parts(Vec3::new(x, 0.0, 0.0), Quat::from_rotation_z(PI / 2.0));
    let hinge = join(&mut world, HINGE, [post, door], [up(0.0), up(-0.5)]);
    run(&mut world, 10.0);
    let state = world.body(door).unwrap();
    close((state.pose().rotation * Vec3::Y).y, 1.0, 1.0e-4);
    // Without friction it turns on, and the angle counts the turns.
    close(world.joint_position(hinge).unwrap(), 20.0, 0.3);
    close(state.spin().y, 2.0, 0.02);
}

#[test]
fn a_hinge_stops_at_its_limits() {
    let mut world = world();
    let post = world.add_body(Body::fixed()).unwrap();
    let arm = add(&mut world, at(0.5, 0.0, 0.0), cuboid(0.5, 0.05, 0.05));
    let kind = JointKind::Hinge { limits: Some([-0.6, 0.3]), motor: None };
    let hinge =
        join(&mut world, kind, [post, arm], [along_z(0.0, 0.0, 0.0), along_z(-0.5, 0.0, 0.0)]);
    let mut lowest = 0.0f32;
    for _ in 0..180 {
        world.step(STEP).unwrap();
        lowest = lowest.min(world.joint_position(hinge).unwrap());
    }
    close(lowest, -0.6, 0.02);
    close(world.joint_position(hinge).unwrap(), -0.6, 5.0e-3);
}

#[test]
fn a_motor_reaches_its_speed_and_no_more_than_its_strength() {
    let mut world = floating();
    let post = world.add_body(Body::fixed()).unwrap();
    let wheel = add(
        &mut world,
        at(0.0, 0.0, 0.0),
        Collider::new(Shape::cuboid(Vec3::new(0.3, 0.3, 0.1)).unwrap()),
    );
    let inertia = world.body(wheel).unwrap().inertia().z_axis.z;
    let kind = JointKind::Hinge { limits: None, motor: Some(Motor::speed(10.0, 4.0 * inertia)) };
    let hinge = join(&mut world, kind, [post, wheel], [along_z(0.0, 0.0, 0.0); 2]);
    run(&mut world, 1.0);
    // The strength allows 4 rad/s².
    close(world.body(wheel).unwrap().spin().z, 4.0, 0.02);
    close(world.joint_load(hinge).unwrap()[1], 4.0 * inertia, 0.01 * inertia);
    run(&mut world, 2.0);
    close(world.body(wheel).unwrap().spin().z, 10.0, 1.0e-3);
}

#[test]
fn a_servo_holds_an_angle_against_gravity() {
    let mut world = world();
    let post = world.add_body(Body::fixed()).unwrap();
    let arm = add(&mut world, at(0.5, 0.0, 0.0).mass(2.0), cuboid(0.5, 0.05, 0.05));
    let spring = Spring::new(400.0, 40.0);
    let kind = JointKind::Hinge { limits: None, motor: Some(Motor::target(0.5, spring, 1000.0)) };
    let hinge =
        join(&mut world, kind, [post, arm], [along_z(0.0, 0.0, 0.0), along_z(-0.5, 0.0, 0.0)]);
    run(&mut world, 5.0);
    let angle = world.joint_position(hinge).unwrap();
    // The spring gives until it carries the weight.
    close(400.0 * (0.5 - angle), 2.0 * 9.81 * 0.5 * angle.cos(), 0.05);
}

#[test]
fn a_slider_moves_along_its_axis_only() {
    let mut world = world();
    let rail = world.add_body(Body::fixed()).unwrap();
    let tilt = Quat::from_rotation_z(-0.5);
    let cart = add(&mut world, Body::dynamic().rotation(tilt), cuboid(0.2, 0.1, 0.1));
    let kind = JointKind::Slider { limits: Some([-1.0, 3.0]), motor: None };
    let frames = [Pose::from_rotation(tilt), Pose::from_translation(Vec3::new(0.0, 0.3, 0.0))];
    let slider = join(&mut world, kind, [rail, cart], frames);
    world.set_pose(cart, Pose::from_parts(tilt * Vec3::new(0.0, -0.3, 0.0), tilt)).unwrap();
    run(&mut world, 1.0);
    close(world.joint_position(slider).unwrap(), 0.5 * 9.81 * 0.5f32.sin(), 0.03);
    run(&mut world, 2.0);
    close(world.joint_position(slider).unwrap(), 3.0, 5.0e-3);
    let state = world.body(cart).unwrap();
    let anchor = tilt.inverse() * (state.pose() * frames[1].translation);
    assert!(anchor.y.abs() < 2.0e-3 && anchor.z.abs() < 1.0e-3, "{anchor}");
    assert!(state.pose().rotation.angle_between(tilt) < 2.0e-3);
}

#[test]
fn a_lift_motor_raises_a_load() {
    let mut world = world();
    let shaft = world.add_body(Body::fixed()).unwrap();
    let cabin = add(&mut world, at(0.0, 0.0, 0.0).mass(100.0), cuboid(1.0, 0.1, 1.0));
    let up = Pose::from_rotation(Quat::from_rotation_z(PI / 2.0));
    let kind =
        JointKind::Slider { limits: Some([0.0, 4.0]), motor: Some(Motor::speed(1.0, 3000.0)) };
    let slider = join(&mut world, kind, [shaft, cabin], [up; 2]);
    let load = add(&mut world, at(0.7, 0.35, 0.0).mass(50.0), cuboid(0.2, 0.2, 0.2));
    run(&mut world, 3.0);
    // It needs 0.1 s to get up to speed.
    close(world.joint_position(slider).unwrap(), 2.95, 0.02);
    // Half the floor and half the load above the slider.
    close(position(&world, load).y, 2.95 + 0.1 + 0.2, 0.02);
    close(world.joint_load(slider).unwrap()[0], 150.0 * 9.81, 30.0);
}

#[test]
fn a_spring_swings_with_its_frequency() {
    let mut world = floating();
    let hook = world.add_body(Body::fixed()).unwrap();
    let body = add(&mut world, at(1.3, 0.0, 0.0).mass(2.0), ball(0.1));
    let spring = Spring::new(80.0, 0.0);
    let kind = JointKind::Distance { limits: [0.0, f32::INFINITY], spring: Some((1.0, spring)) };
    join(&mut world, kind, [hook, body], [Pose::IDENTITY; 2]);
    let mut crossings = Vec::new();
    let mut last = 0.3;
    for step in 0..600 {
        world.step(STEP).unwrap();
        let x = position(&world, body).x - 1.0;
        if last > 0.0 && x <= 0.0 {
            crossings.push((step as f32 + last / (last - x)) * STEP);
        }
        last = x;
    }
    let period = (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f32;
    close(period, 2.0 * PI * (2.0 / 80.0f32).sqrt(), 5.0e-3);
}

#[test]
fn a_rope_holds_only_when_it_is_taut() {
    let mut world = world();
    let hook = world.add_body(Body::fixed()).unwrap();
    let body = add(&mut world, at(0.0, -0.5, 0.0), ball(0.1));
    join(
        &mut world,
        JointKind::Distance { limits: [0.0, 2.0], spring: None },
        [hook, body],
        [Pose::IDENTITY; 2],
    );
    run(&mut world, 0.5);
    close(position(&world, body).y, -0.5 - 0.5 * 9.81 * 0.25, 0.03);
    run(&mut world, 2.0);
    close(position(&world, body).y, -2.0, 0.01);
}

#[test]
fn a_mount_carries_sideways_and_upright_loads() {
    let mut world = world();
    let base = world.add_body(Body::fixed()).unwrap();
    let body = add(&mut world, at(0.0, 0.0, 0.0).mass(3.0), ball(0.1));
    let kind =
        JointKind::Mount { stiffness: Vec3::new(500.0, 1000.0, 500.0), damping: Vec3::splat(40.0) };
    join(&mut world, kind, [base, body], [Pose::IDENTITY; 2]);
    for _ in 0..240 {
        world.apply_force(body, Vec3::new(50.0, 0.0, 0.0), Vec3::ZERO).unwrap();
        world.step(STEP).unwrap();
    }
    close(position(&world, body).x, 0.1, 1.0e-3);
    close(position(&world, body).y, -3.0 * 9.81 / 1000.0, 1.0e-3);
}

#[test]
fn gears_turn_with_their_ratio_for_many_turns() {
    let mut world = floating();
    let frame_body = world.add_body(Body::fixed()).unwrap();
    let mut gear = |x: f32, motor| {
        let body = add(
            &mut world,
            at(x, 0.0, 0.0),
            Collider::new(Shape::cuboid(Vec3::new(0.3, 0.3, 0.1)).unwrap()),
        );
        let kind = JointKind::Hinge { limits: None, motor };
        (
            body,
            join(
                &mut world,
                kind,
                [frame_body, body],
                [along_z(x, 0.0, 0.0), along_z(0.0, 0.0, 0.0)],
            ),
        )
    };
    let (first, one) = gear(0.0, Some(Motor::speed(6.0, 1.0e4)));
    let (second, two) = gear(2.0, None);
    // Three times as fast, the other way round.
    join(
        &mut world,
        JointKind::Gear { ratio: 1.0 / 3.0 },
        [first, second],
        [along_z(0.0, 0.0, 0.0); 2],
    );
    run(&mut world, 20.0);
    let [a, b] = [one, two].map(|hinge| world.joint_position(hinge).unwrap());
    assert!(a > 100.0, "{a}");
    close(a + b / 3.0, 0.0, 0.01);
}

#[test]
fn a_weld_carries_a_cantilever() {
    let mut world = world();
    let wall = world.add_body(Body::fixed()).unwrap();
    let mut last = (wall, frame(0.0, 0.0, 0.0));
    let mut tip = wall;
    for k in 0..6 {
        tip = add(
            &mut world,
            at(0.2 + 0.4 * k as f32, 0.0, 0.0),
            cuboid(0.2, 0.1, 0.1).density(500.0),
        );
        join(&mut world, RIGID, [last.0, tip], [last.1, frame(-0.2, 0.0, 0.0)]);
        last = (tip, frame(0.2, 0.0, 0.0));
    }
    run(&mut world, 8.0);
    let drop = -position(&world, tip).y;
    assert!(drop < 0.1, "it sags by {drop} m");
    assert!(world.body(tip).unwrap().is_sleeping());
}

#[test]
fn a_ball_joint_keeps_within_its_cone_and_twist() {
    let mut world = world();
    let hook = world.add_body(Body::fixed()).unwrap();
    let limb = add(
        &mut world,
        at(0.4, 0.0, 0.0).spin(Vec3::new(20.0, 0.0, 6.0)),
        Collider::new(Shape::cuboid(Vec3::new(0.4, 0.1, 0.1)).unwrap()),
    );
    let kind = JointKind::Ball { swing: Some(0.7), twist: Some([-0.4, 0.4]), spring: None };
    join(&mut world, kind, [hook, limb], [frame(0.0, 0.0, 0.0), frame(-0.4, 0.0, 0.0)]);
    for step in 0..600 {
        world.step(STEP).unwrap();
        let turn = world.body(limb).unwrap().pose().rotation;
        let axis = turn * Vec3::X;
        let swing = axis.x.acos();
        let twist = 2.0 * (Quat::from_rotation_arc(Vec3::X, axis).inverse() * turn).x.asin();
        assert!(swing < 0.75 && twist.abs() < 0.45, "step {step}: swing {swing}, twist {twist}");
    }
    let axis = world.body(limb).unwrap().pose().rotation * Vec3::X;
    close(axis.x.acos(), 0.7, 0.01);
}

#[test]
fn a_joint_breaks_above_its_load_only() {
    for (strength, breaks) in [(110.0, false), (90.0, true)] {
        let mut world = world();
        let hook = world.add_body(Body::fixed()).unwrap();
        let body = add(&mut world, at(0.0, 0.0, 0.0).mass(100.0 / 9.81), ball(0.2));
        let joint =
            Joint::new(RIGID, [hook, body], [Pose::IDENTITY; 2]).breaks_at(strength, f32::INFINITY);
        let joint = world.add_joint(joint).unwrap();
        let mut broke = false;
        for _ in 0..60 {
            world.step(STEP).unwrap();
            broke |= world.events().iter().any(
                |event| matches!(event, Event::JointBroke { joint: name, .. } if *name == joint),
            );
        }
        assert_eq!(broke, breaks);
        assert_eq!(world.joint(joint).is_none(), breaks);
        assert_eq!(position(&world, body).y < -1.0, breaks);
    }
}

#[test]
fn a_blow_breaks_a_joint_even_if_it_is_over_within_the_step() {
    // 60 N s in a step are 3600 N, pulled or by a ball that flies into it.
    for (strength, breaks) in [(4000.0, false), (3000.0, true)] {
        for ball_hits in [false, true] {
            let mut world = floating();
            let hook = world.add_body(Body::fixed()).unwrap();
            let body = add(&mut world, at(0.0, 0.0, 0.0).mass(10.0), ball(0.2));
            let joint = Joint::new(RIGID, [hook, body], [Pose::IDENTITY; 2]);
            world.add_joint(joint.breaks_at(strength, f32::INFINITY)).unwrap();
            if ball_hits {
                let start = at(-0.45, 0.0, 0.0).velocity(Vec3::X * 6.0).mass(10.0);
                add(&mut world, start, ball(0.2));
            } else {
                world.apply_impulse(body, Vec3::X * 60.0, Vec3::ZERO).unwrap();
            }
            let mut broke = false;
            for _ in 0..10 {
                world.step(STEP).unwrap();
                let events = world.events();
                broke |= events.iter().any(|event| matches!(event, Event::JointBroke { .. }));
            }
            assert_eq!(broke, breaks, "{strength} N, hit by a ball: {ball_hits}");
        }
    }
}

#[test]
fn joined_bodies_only_touch_if_they_should() {
    for collide in [false, true] {
        let mut world = floating();
        let a = add(&mut world, at(0.0, 0.0, 0.0), ball(0.5));
        let b = add(&mut world, at(0.6, 0.0, 0.0), ball(0.5));
        let kind = JointKind::Distance { limits: [0.0, 3.0], spring: None };
        world.add_joint(Joint::new(kind, [a, b], [Pose::IDENTITY; 2]).collide(collide)).unwrap();
        run(&mut world, 2.0);
        let apart = position(&world, a).distance(position(&world, b));
        if collide { assert!(apart > 0.98) } else { close(apart, 0.6, 1.0e-5) }
    }
}

#[test]
fn long_chains_that_whip_stay_closed() {
    // The links hit each other at high speed.
    for load in [1.0, 100.0] {
        let mut world = world();
        chain(&mut world, 30, load);
        for step in 0..900 {
            world.step(STEP).unwrap();
            let gap = gap(&world);
            assert!(gap < 0.05, "load {load}, step {step}: a joint opened by {gap} m");
        }
    }
}

#[test]
fn a_chain_that_is_thrown_at_a_wall_stops_in_one_piece() {
    let mut all = Vec::new();
    for speed in (0..40).map(|k| 40.0 + 7.0 * k as f32) {
        let mut world = floating();
        add(&mut world, Body::fixed().position(Vec3::new(5.0, 0.0, 0.0)), cuboid(0.01, 5.0, 5.0));
        let mut last: Option<BodyHandle> = None;
        let mut links = Vec::new();
        for k in 0..6 {
            // Across its way, bent so that some links hit first.
            let place =
                at(0.05 * k as f32, 0.4 * k as f32, 0.0).velocity(Vec3::new(speed, 0.0, 0.0));
            let link = add(&mut world, place.mass(1.0), cuboid(0.04, 0.15, 0.04));
            if let Some(last) = last {
                join(
                    &mut world,
                    BALL,
                    [last, link],
                    [frame(0.0, 0.2, 0.0), frame(-0.05, -0.2, 0.0)],
                );
            }
            last = Some(link);
            links.push(link);
        }
        let mut widest = 0.0f32;
        for _ in 0..60 {
            world.step(STEP).unwrap();
            widest = widest.max(gap(&world));
        }
        all.push(widest);
        let left = gap(&world);
        assert!(left < 0.02, "{speed} m/s: a joint is still open by {left} m");
        for link in links {
            assert!(position(&world, link).x < 5.0, "{speed} m/s: a link passed the wall");
        }
    }
    // The hits are too hard for the joints, and how far one opens depends on
    // the smallest things. Those of Box3D open by 0.05 m to 0.14 m at 60, 150
    // and 300 m/s.
    all.sort_by(f32::total_cmp);
    assert!(all[20] < 0.14, "half of the hits open a joint by {} m", all[20]);
    assert!(all[39] < 0.4, "a joint opened by {} m", all[39]);
}

#[test]
fn a_chain_that_flails_in_flight_keeps_its_course() {
    for whip in [3.0, 30.0] {
        let mut world = floating();
        let mut links = Vec::new();
        for k in 0..20 {
            // Both ends swing around the middle and hit the rest of the chain.
            let off = k as f32 - 9.5;
            let velocity =
                Vec3::new(20.0, whip * off * off.abs().sqrt(), 0.1 * whip * (k % 3) as f32);
            let place = at(0.4 * off, 0.0, 0.0).velocity(velocity);
            let link = add(&mut world, place.mass(1.0), cuboid(0.18, 0.05, 0.05));
            if let Some(&last) = links.last() {
                join(&mut world, BALL, [last, link], [frame(0.2, 0.0, 0.0), frame(-0.2, 0.0, 0.0)]);
            }
            links.push(link);
        }
        let middle = |world: &World, of: fn(&World, BodyHandle) -> Vec3| {
            links.iter().map(|&link| of(world, link)).sum::<Vec3>() / links.len() as f32
        };
        let (start, speed) = (middle(&world, position), middle(&world, velocity));
        run(&mut world, 5.0);
        // Whenever links stopped each other, the chain would fall behind.
        let off = (middle(&world, position) - start - 5.0 * speed).length();
        assert!(off < 0.01, "whip {whip}: it is {off} m off its course");
    }
}
