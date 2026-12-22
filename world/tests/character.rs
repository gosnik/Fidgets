//! A character among walls, slopes, steps, platforms and loose bodies.

mod common;
use common::*;

/// From the center of the capsule to its lowest point.
const HEIGHT: f32 = 0.9;
const SKIN: f32 = 0.02;

fn character(x: f32, y: f32, z: f32) -> Character {
    Character::new(CharacterSettings::default(), Vec3::new(x, y + HEIGHT + SKIN, z)).unwrap()
}

fn walk(world: &mut World, character: &mut Character, velocity: Vec3, seconds: f32) {
    for _ in 0..(seconds / STEP).round() as u32 {
        character.step(world, velocity, STEP, &QueryFilter::default()).unwrap();
        world.step(STEP).unwrap();
    }
}

fn feet(character: &Character) -> f32 {
    character.position().y - HEIGHT - SKIN
}

/// A slope that starts at the origin and rises along X.
fn slope(world: &mut World, degrees: f32) {
    let turn = Quat::from_rotation_z(degrees.to_radians());
    let place = turn * Vec3::new(10.0, -0.5, 0.0);
    add(world, Body::fixed().position(place).rotation(turn), cuboid(10.0, 0.5, 5.0));
}

#[test]
fn it_walks_and_stands_exactly() {
    let mut world = world();
    ground(&mut world);
    let mut one = character(0.0, 0.0, 0.0);
    walk(&mut world, &mut one, Vec3::new(3.0, 0.0, 4.0), 2.0);
    close(one.position().x, 6.0, 1.0e-3);
    close(one.position().z, 8.0, 1.0e-3);
    close(feet(&one), 0.0, 1.0e-3);
    let place = one.position();
    walk(&mut world, &mut one, Vec3::ZERO, 10.0);
    assert!((one.position() - place).length() < 1.0e-4, "it moved to {}", one.position());
}

#[test]
fn it_climbs_slopes_up_to_the_limit_at_full_speed() {
    for degrees in [20.0f32, 45.0] {
        let mut world = world();
        ground(&mut world);
        slope(&mut world, degrees);
        let mut one = character(-1.0, 0.0, 0.0);
        walk(&mut world, &mut one, Vec3::new(3.0, 0.0, 0.0), 2.0);
        close(one.position().x, 5.0, 0.05);
        // The round end touches a slope beside its lowest point.
        let angle = degrees.to_radians();
        let above = (0.35 + SKIN) * (1.0 / angle.cos() - 1.0);
        close(feet(&one), 5.0 * angle.tan() + above, 0.06);
        assert!(one.ground().is_some());
        // And stands there without sliding.
        let place = one.position();
        walk(&mut world, &mut one, Vec3::ZERO, 5.0);
        assert!((one.position() - place).length() < 1.0e-3, "it slid to {}", one.position());
        // Downhill it never leaves the ground.
        for _ in 0..90 {
            walk(&mut world, &mut one, Vec3::new(-3.0, 0.0, 0.0), STEP);
            assert!(one.ground().is_some(), "{degrees}°: in the air at {}", one.position());
        }
    }
    let mut world = world();
    ground(&mut world);
    slope(&mut world, 60.0);
    let mut one = character(-1.0, 0.0, 0.0);
    walk(&mut world, &mut one, Vec3::new(4.0, 0.0, 0.0), 4.0);
    close(feet(&one), 0.0, 0.001);
    let place = one.position();
    for _ in 0..60 {
        walk(&mut world, &mut one, Vec3::new(4.0, 0.0, 0.0), STEP);
        assert!((one.position() - place).length() < 0.001, "it trembles at {}", one.position());
        assert!(one.ground().is_some());
    }
}

#[test]
fn it_slides_down_what_is_too_steep() {
    let mut world = world();
    ground(&mut world);
    slope(&mut world, 60.0);
    let mut one = character(3.0, 3.0 * 60.0f32.to_radians().tan() + 1.0, 0.0);
    walk(&mut world, &mut one, Vec3::ZERO, 4.0);
    close(feet(&one), 0.0, 0.01);
}

#[test]
fn it_climbs_stairs_and_walks_down_them() {
    let mut world = world();
    ground(&mut world);
    for k in 0..10 {
        let height = 0.25 * (k + 1) as f32;
        let place = Vec3::new(1.0 + 0.4 * k as f32 + 5.0, 0.5 * height, 0.0);
        add(&mut world, Body::fixed().position(place), cuboid(5.0, 0.5 * height, 2.0));
    }
    let mut one = character(-1.0, 0.0, 0.0);
    walk(&mut world, &mut one, Vec3::new(2.0, 0.0, 0.0), 4.0);
    close(feet(&one), 2.5, 0.01);
    close(one.position().x, 7.0, 0.1);
    for _ in 0..240 {
        walk(&mut world, &mut one, Vec3::new(-2.0, 0.0, 0.0), STEP);
        assert!(one.ground().is_some(), "in the air at {}", one.position());
    }
    close(feet(&one), 0.0, 0.01);
}

#[test]
fn it_stops_at_walls_and_slides_along_them() {
    for thin in [0.5, 0.005] {
        for speed in [2.0, 60.0] {
            let mut world = world();
            ground(&mut world);
            add(
                &mut world,
                Body::fixed().position(Vec3::new(2.0, 2.0, 0.0)),
                cuboid(thin, 2.0, 30.0),
            );
            let mut one = character(0.0, 0.0, -10.0);
            walk(&mut world, &mut one, Vec3::new(speed, 0.0, 1.0), 2.0);
            close(one.position().x, 2.0 - thin - 0.35 - SKIN, 0.005);
            close(one.position().z, -8.0, 0.02);
            close(feet(&one), 0.0, 1.0e-3);
        }
    }
}

#[test]
fn it_rests_in_corners_and_under_low_ceilings() {
    let mut world = world();
    ground(&mut world);
    // Two walls that meet at 40 degrees, and a wedge of a ceiling.
    for side in [-1.0f32, 1.0] {
        let turn = Quat::from_rotation_y(side * 20.0f32.to_radians());
        let place = turn * Vec3::new(-5.0, 2.0, side * 0.5);
        add(&mut world, Body::fixed().position(place).rotation(turn), cuboid(5.0, 2.0, 0.5));
    }
    let mut one = character(-4.0, 0.0, 0.1);
    walk(&mut world, &mut one, Vec3::new(5.0, 0.0, 0.0), 2.0);
    let place = one.position();
    let mut path = 0.0;
    for _ in 0..60 {
        let before = one.position();
        walk(&mut world, &mut one, Vec3::new(5.0, 0.0, 0.0), STEP);
        path += one.position().distance(before);
    }
    assert!(path < 0.01, "it trembles by {path} m per second");
    // Both walls leave room for the radius.
    let reach = (0.35 + SKIN) / 20.0f32.to_radians().sin();
    close(place.x, -reach, 0.05);

    let turn = Quat::from_rotation_z(-20.0f32.to_radians());
    let low = Body::fixed().position(Vec3::new(20.0, 2.5, 0.0)).rotation(turn);
    add(&mut world, low, cuboid(5.0, 0.2, 5.0));
    let mut two = character(10.0, 0.0, 0.0);
    walk(&mut world, &mut two, Vec3::new(5.0, 0.0, 0.0), 4.0);
    // Where the lower face leaves room for the radius and the gap above the
    // upper end, whose center is at 1.47 m.
    let slope = 20.0f32.to_radians();
    let room = 2.5 - (0.2 + 0.35 + SKIN) / slope.cos() - (HEIGHT + SKIN + 0.55);
    close(two.position().x, 20.0 + room / slope.tan(), 0.01);
    close(feet(&two), 0.0, 1.0e-3);
}

#[test]
fn it_jumps_as_high_as_it_should() {
    let mut world = world();
    ground(&mut world);
    let mut one = character(0.0, 0.0, 0.0);
    walk(&mut world, &mut one, Vec3::ZERO, 0.1);
    one.jump(5.0);
    let (mut highest, mut air) = (0.0f32, 0);
    for _ in 0..90 {
        walk(&mut world, &mut one, Vec3::new(1.0, 0.0, 0.0), STEP);
        highest = highest.max(feet(&one));
        air += u32::from(one.ground().is_none());
    }
    close(highest, 25.0 / (2.0 * 9.81), 0.01);
    close(air as f32 * STEP, 2.0 * 5.0 / 9.81, 2.0 * STEP);
    close(one.position().x, 1.5, 0.01);
    // A ceiling ends the jump.
    add(&mut world, Body::fixed().position(Vec3::new(1.5, 2.6, 0.0)), cuboid(2.0, 0.5, 2.0));
    one.jump(5.0);
    let mut highest = 0.0f32;
    for _ in 0..24 {
        walk(&mut world, &mut one, Vec3::ZERO, STEP);
        highest = highest.max(feet(&one));
    }
    // It has 2.1 m, and is back after 0.3 s instead of a second.
    close(highest, 2.1 - 2.0 * (HEIGHT + SKIN), 0.02);
    assert!(one.ground().is_some(), "it sticks to the ceiling: {one:?}");
}

#[test]
fn platforms_carry_it() {
    for (velocity, spin) in [
        (Vec3::new(2.0, 0.0, 1.0), 0.0),
        (Vec3::new(0.0, 1.5, 0.0), 0.0),
        (Vec3::new(0.0, -1.5, 0.0), 0.0),
        (Vec3::ZERO, 1.0),
    ] {
        let mut world = world();
        let platform = Body::kinematic()
            .position(Vec3::new(0.0, 9.5, 0.0))
            .velocity(velocity)
            .spin(Vec3::new(0.0, spin, 0.0));
        let platform = add(&mut world, platform, cuboid(4.0, 0.5, 4.0));
        let mut one = character(2.0, 10.0, 0.0);
        walk(&mut world, &mut one, Vec3::ZERO, 2.0);
        let pose = world.body(platform).unwrap().pose();
        let wanted = pose * Vec3::new(2.0, 0.5 + HEIGHT + SKIN, 0.0);
        let found = one.position();
        assert!((found - wanted).length() < 0.01, "{velocity} {spin}: {found}, not {wanted}");
        assert!(one.ground().is_some());
    }
}

#[test]
fn it_pushes_light_bodies_and_not_heavy_ones() {
    let push = |mass: f32| {
        let mut world = world();
        ground(&mut world);
        let crate_ = add(&mut world, at(1.5, 0.5, 0.0).mass(mass), cuboid(0.5, 0.5, 0.5));
        let mut one = character(0.0, 0.0, 0.0);
        walk(&mut world, &mut one, Vec3::new(2.0, 0.0, 0.0), 3.0);
        (position(&world, crate_).x - 1.5, one.position().x)
    };
    // 800 N against a friction of 0.6: up to 136 kg.
    let (moved, reached) = push(40.0);
    assert!(moved > 4.0 && reached > 4.0, "the light one moved by {moved}");
    let (moved, reached) = push(200.0);
    assert!(moved < 0.02, "the heavy one moved by {moved}");
    close(reached, 1.0 - 0.35 - SKIN, 0.02);
}

#[test]
fn it_loads_what_it_stands_on() {
    // A seesaw goes down on its side.
    let mut world = world();
    let post = world.add_body(Body::fixed().position(Vec3::new(0.0, 1.0, 0.0))).unwrap();
    let plank = add(&mut world, at(0.0, 1.0, 0.0).mass(40.0), cuboid(2.0, 0.05, 0.5));
    let frame = Pose::from_rotation(Quat::from_rotation_arc(Vec3::X, Vec3::Z));
    let hinge = JointKind::Hinge { limits: Some([-0.3, 0.3]), motor: None };
    world.add_joint(Joint::new(hinge, [post, plank], [frame; 2])).unwrap();
    let mut one = character(1.5, 1.05, 0.0);
    walk(&mut world, &mut one, Vec3::ZERO, 1.0);
    let tilt = world.body(plank).unwrap().pose().rotation * Vec3::X;
    assert!(tilt.y < -0.2, "the plank points along {tilt}");
}

#[test]
fn a_body_that_follows_it_stops_others() {
    let mut world = world();
    ground(&mut world);
    let shape = Collider::new(Shape::capsule(0.55, 0.35).unwrap());
    let mut one = character(0.0, 0.0, 0.0);
    let body = add(&mut world, Body::kinematic().position(one.position()), shape);
    one.attach(Some(body));
    let shot = add(&mut world, at(3.0, 1.0, 0.0).velocity(Vec3::new(-8.0, 0.0, 0.0)), ball(0.2));
    walk(&mut world, &mut one, Vec3::new(0.5, 0.0, 0.0), 1.0);
    assert!(position(&world, shot).x > one.position().x, "the ball went through");
    assert!((position(&world, body) - one.position()).length() < 1.0e-3);
    // The ball is in its way for a moment.
    assert!((0.45..0.5).contains(&one.position().x), "it got to {}", one.position().x);
}

#[test]
fn it_glides_over_the_seams_of_a_mesh() {
    let mut world = world();
    let (mut vertices, mut triangles) = (Vec::new(), Vec::new());
    for x in 0..=40u32 {
        for z in 0..=10u32 {
            vertices.push(Vec3::new(0.37 * x as f32 - 2.0, 0.0, 0.37 * z as f32 - 1.85));
            if x < 40 && z < 10 {
                let at = x * 11 + z;
                triangles.extend([[at, at + 1, at + 11], [at + 1, at + 12, at + 11]]);
            }
        }
    }
    let mesh = Shape::mesh(vertices, triangles).unwrap();
    add(&mut world, Body::fixed(), Collider::new(mesh));
    let mut one = character(0.0, 0.0, 0.1);
    for step in 1..=240 {
        walk(&mut world, &mut one, Vec3::new(3.0, 0.0, 0.1), STEP);
        close(feet(&one), 0.0, 1.0e-3);
        close(one.position().x, 3.0 * STEP * step as f32, 2.0e-3);
    }
}

#[test]
fn a_long_walk_through_a_level_never_gets_stuck_inside() {
    let mut world = world();
    ground(&mut world);
    slope(&mut world, 30.0);
    // Blocks of many sizes and turns, and a fence around them.
    for k in 0..60u32 {
        let place = Vec3::new((k * 7 % 23) as f32 - 11.0, 0.2, (k * 11 % 19) as f32 - 9.0);
        let turn =
            Quat::from_scaled_axis(Vec3::new(0.2 * (k % 4) as f32, k as f32, 0.1 * (k % 3) as f32));
        let size = 0.2 + 0.15 * (k % 6) as f32;
        add(
            &mut world,
            Body::fixed().position(place).rotation(turn),
            cuboid(size, 0.5 * size, 1.0),
        );
    }
    for (x, z) in [(13.0, 0.0), (-13.0, 0.0), (0.0, 11.0), (0.0, -11.0)] {
        let size = if x == 0.0 { [13.0, 5.0, 0.1] } else { [0.1, 5.0, 11.0] };
        add(
            &mut world,
            Body::fixed().position(Vec3::new(x, 5.0, z)),
            cuboid(size[0], size[1], size[2]),
        );
    }
    let shape = Shape::capsule(0.55, 0.35).unwrap();
    for first in 1..=8u32 {
        let mut one = character(0.0, 6.0, 0.0);
        let mut path = 0.0;
        let mut seed = first;
        let mut velocity = Vec3::ZERO;
        for step in 0..7200 {
            if step % 45 == 0 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let angle = (seed >> 8) as f32;
                velocity = 6.0 * Vec3::new(angle.cos(), 0.0, angle.sin());
                if seed >> 30 == 0 {
                    one.jump(5.0);
                }
            }
            let before = one.position();
            walk(&mut world, &mut one, velocity, STEP);
            path += one.position().distance(before);
            let place = one.position();
            assert!(
                place.x.abs() < 13.0 && place.z.abs() < 11.0 && feet(&one) > -SKIN,
                "out at {place}"
            );
            let inside =
                world.overlap(&shape, Pose::from_translation(place), &QueryFilter::default());
            let what = inside.unwrap().first().and_then(|&it| world.collider_body(it));
            let what = what.and_then(|it| world.body(it)).map(|it| it.pose());
            assert!(what.is_none(), "walk {first}, step {step}: at {place} inside {what:?}");
        }
        assert!(path > 200.0, "it only got {path} m far in two minutes");
    }
}

/// A light box that carries a load moves only once friction gives way, which
/// takes more than to bring the box alone up to speed.
#[test]
fn it_pushes_with_all_its_strength_against_what_resists() {
    let run = |strength: f32| {
        let mut world = world();
        ground(&mut world);
        let size = Vec3::new(1.0, 0.8, 1.0);
        let block = cuboid(0.5, 0.4, 0.5).density(5.0 / (size.x * size.y * size.z)).friction(0.5);
        let block = add(&mut world, Body::dynamic().position(Vec3::new(1.5, 0.4, 0.0)), block);
        // Slides up and down only.
        let load = Body {
            lock_movement: [true, false, true],
            lock_turning: [true; 3],
            ..Body::dynamic().position(Vec3::new(1.5, 1.1, 0.0))
        };
        add(&mut world, load, cuboid(0.3, 0.3, 0.3).density(100.0 / 0.216).friction(0.5));
        let settings = CharacterSettings { strength, ..CharacterSettings::default() };
        let mut one = Character::new(settings, Vec3::new(0.0, HEIGHT + SKIN, 0.0)).unwrap();
        walk(&mut world, &mut one, 2.0 * Vec3::X, 2.0);
        world.body(block).unwrap().pose().translation.x - 1.5
    };
    // Friction below holds 515 N, and that of the load 490 N.
    let (weak, strong) = (run(900.0), run(1200.0));
    assert!(weak.abs() < 0.01, "900 N moved it by {weak} m");
    assert!(strong > 0.2, "1200 N moved it by {strong} m");
}

#[test]
fn moving_walls_push_it() {
    let mut world = world();
    ground(&mut world);
    let wall =
        Body::kinematic().position(Vec3::new(-2.0, 1.5, 0.0)).velocity(Vec3::new(2.0, 0.0, 0.0));
    let wall = add(&mut world, wall, cuboid(0.5, 1.5, 3.0));
    let mut one = character(0.0, 0.0, 0.0);
    let shape = Shape::capsule(0.55, 0.35).unwrap();
    for _ in 0..180 {
        walk(&mut world, &mut one, Vec3::ZERO, STEP);
        // It moves before the wall does, which may take up some of the gap.
        let room = one.position().x - 0.35 - (position(&world, wall).x + 0.5);
        assert!(room > -2.0 * STEP, "the wall is {} m in it", -room);
    }
    one.step(&mut world, Vec3::ZERO, STEP, &QueryFilter::default()).unwrap();
    let pose = Pose::from_translation(one.position());
    assert!(world.overlap(&shape, pose, &QueryFilter::default()).unwrap().is_empty());
    close(one.position().x, 4.0 + 0.5 + 0.35 + 0.5 * SKIN, 0.02);
    close(feet(&one), 0.0, 0.01);
}

#[test]
fn it_walks_along_a_wall_that_leans_over_it() {
    let mut world = world();
    ground(&mut world);
    let lean = Quat::from_rotation_z(30.0f32.to_radians());
    let wall = Body::fixed().position(Vec3::new(2.0, 1.5, 0.0)).rotation(lean);
    add(&mut world, wall, cuboid(0.1, 4.0, 30.0));
    let mut one = character(-1.0, 0.0, -5.0);
    walk(&mut world, &mut one, Vec3::new(2.0, 0.0, 2.0), 3.0);
    let stop = one.position();
    walk(&mut world, &mut one, Vec3::new(2.0, 0.0, 2.0), 2.0);
    // The wall only stops the part of the way that leads into it.
    close(one.position().z - stop.z, 4.0, 0.05);
    close(one.position().x, stop.x, 0.01);
    close(feet(&one), 0.0, 0.01);
}

#[test]
fn a_jump_keeps_the_speed_of_the_platform() {
    let mut world = world();
    let platform =
        Body::kinematic().position(Vec3::new(0.0, 9.5, 0.0)).velocity(Vec3::new(3.0, 1.0, -2.0));
    let platform = add(&mut world, platform, cuboid(4.0, 0.5, 4.0));
    let mut one = character(1.0, 10.0, 0.5);
    walk(&mut world, &mut one, Vec3::ZERO, 0.5);
    let offset = one.position() - position(&world, platform);
    one.jump(4.0);
    let mut highest = 0.0f32;
    for _ in 0..90 {
        walk(&mut world, &mut one, Vec3::ZERO, STEP);
        highest = highest.max(one.position().y - position(&world, platform).y - offset.y);
    }
    assert!(one.ground().is_some());
    let landed = one.position() - position(&world, platform);
    assert!((landed - offset).length() < 0.01, "from {offset} to {landed}");
    // As high above the platform as above the ground.
    close(highest, 16.0 / (2.0 * 9.81), 0.03);
}

#[test]
fn it_cannot_walk_through_a_thin_wall_that_comes_fast() {
    for speed in [5.0, 10.0, 15.0] {
        let mut world = world();
        ground(&mut world);
        let wall = Body::kinematic()
            .position(Vec3::new(-4.0, 1.5, 0.0))
            .velocity(Vec3::new(speed, 0.0, 0.0));
        let wall = add(&mut world, wall, cuboid(0.05, 1.5, 3.0));
        let mut one = character(0.0, 0.0, 0.0);
        walk(&mut world, &mut one, Vec3::new(-6.0, 0.0, 0.0), 1.5);
        let ahead = one.position().x - position(&world, wall).x;
        assert!(ahead > 0.0, "{speed} m/s: it is {} m behind the wall", -ahead);
    }
}

#[test]
fn it_rides_a_loose_cart_that_brakes() {
    let mut world = world();
    let floor = cuboid(50.0, 0.5, 50.0).friction(0.3);
    add(&mut world, Body::fixed().position(Vec3::new(0.0, -0.5, 0.0)), floor);
    let cart = at(0.0, 0.25, 0.0).velocity(Vec3::new(5.0, 0.0, 0.0)).mass(500.0);
    let cart = add(&mut world, cart, cuboid(1.5, 0.25, 1.0).friction(0.3));
    let mut one = character(0.5, 0.5, 0.0);
    walk(&mut world, &mut one, Vec3::ZERO, 0.1);
    let offset = one.position() - position(&world, cart);
    for _ in 0..150 {
        walk(&mut world, &mut one, Vec3::ZERO, STEP);
        assert!(one.ground().is_some());
        let slip = one.position() - position(&world, cart) - offset;
        assert!(slip.length() < 0.005, "it slipped by {slip}");
    }
    assert!(position(&world, cart).x > 2.0);
}

/// Bricks tip, spin and shoot away under its feet, and its own body hits them.
/// None of that may take it along faster than it could run.
#[test]
fn loose_rubble_doesnt_fling_it() {
    for seed in 1..4u32 {
        let mut world = world();
        ground(&mut world);
        let mut random = seed * 77_711;
        let mut random = || {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            (random % 1000) as f32 / 1000.0
        };
        for k in 0..90 {
            let place =
                Vec3::new(3.0 * random() - 1.5, 0.3 + 0.05 * k as f32, 3.0 * random() - 1.5);
            let brick = Body::dynamic().position(place);
            let brick = brick.rotation(Quat::from_rotation_y(6.0 * random()));
            add(&mut world, brick, cuboid(0.125, 0.12, 0.25).density(220.0).friction(0.5));
        }
        for _ in 0..120 {
            world.step(STEP).unwrap();
        }
        let settings = CharacterSettings { strength: 4000.0, ..CharacterSettings::default() };
        let mut one = Character::new(settings, Vec3::new(-4.0, 1.0, 0.0)).unwrap();
        let body = Body::kinematic().position(one.position());
        let own = add(&mut world, body, Collider::new(Shape::capsule(0.55, 0.35).unwrap()));
        one.attach(Some(own));
        let mut climbed = 0;
        for step in 0..1200 {
            let angle = 0.013 * step as f32;
            let goal = Vec3::new(1.5 * angle.cos(), 0.0, 1.2 * (1.7 * angle).sin());
            let way = (goal - one.position()) * Vec3::new(1.0, 0.0, 1.0);
            walk(&mut world, &mut one, 2.0 * way.normalize_or_zero(), STEP);
            let across = one.velocity() * Vec3::new(1.0, 0.0, 1.0);
            assert!(across.length() < 8.0, "seed {seed}, step {step}: flung at {across}");
            assert!(one.position().y < 3.5, "seed {seed}, step {step}: thrown up");
            climbed += usize::from(feet(&one) > 0.15 && one.ground().is_some());
        }
        assert!(climbed > 100, "it was on the rubble in {climbed} steps");
    }
}

/// The end of a light seesaw falls below its feet, but not faster than the
/// character does. All its weight on 5 kg would push it away at 40 g.
#[test]
fn it_cant_press_on_what_falls_away() {
    let mut world = world();
    ground(&mut world);
    add(&mut world, Body::fixed().position(Vec3::new(0.0, 1.0, 0.0)), cuboid(0.02, 1.0, 0.5));
    let plank = Body::dynamic().position(Vec3::new(0.0, 2.05, 0.0)).mass(5.0);
    let plank = add(&mut world, plank, cuboid(1.2, 0.05, 0.3));
    let mut one = character(1.0, 2.1, 0.0);
    for step in 1..=18 {
        walk(&mut world, &mut one, Vec3::ZERO, STEP);
        let end = world.body(plank).unwrap().velocity_at(Vec3::new(1.0, 2.0, 0.0)).y;
        // It learns what a step did after it, so give or take a few.
        let free = -9.81 * STEP * (step + 5) as f32;
        assert!(end > free, "step {step}: the end falls at {end}, and a stone at {free}");
    }
    let place = one.position().y - HEIGHT;
    assert!(place < 2.0, "it still stands at {place}");
}
