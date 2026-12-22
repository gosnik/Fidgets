//! What a step reports, and what happens to things that are removed.
mod common;
use common::*;

#[test]
fn contacts_begin_stay_and_end() {
    let mut world = make(Settings { sleep: None, ..Settings::default() });
    let floor = ground(&mut world);
    let body = add(&mut world, at(0.0, 0.7, 0.0), cuboid(0.2, 0.2, 0.2).events(true));
    let (mut began, mut stayed, mut ended, mut hit) = (0, 0, 0, 0.0);
    let mass = world.body(body).unwrap().mass();
    for step in 0..120 {
        if step == 90 {
            world.set_velocity(body, Vec3::new(0.0, 5.0, 0.0), Vec3::ZERO).unwrap();
        }
        world.step(STEP).unwrap();
        for event in world.events() {
            match event {
                Event::ContactBegan(report) => {
                    began += 1;
                    hit = report.impulse;
                    assert_eq!(report.bodies, [floor, body]);
                    assert!(
                        report.normal.distance(Vec3::Y) < 1.0e-3 && report.point.y.abs() < 0.02
                    );
                }
                Event::ContactStayed(report) => {
                    stayed += 1;
                    if step > 60 && step < 90 {
                        close(report.impulse, mass * 9.81 * STEP, 0.02 * mass * 9.81 * STEP);
                    }
                }
                Event::ContactEnded { bodies, .. } => {
                    ended += 1;
                    assert_eq!(*bodies, [floor, body]);
                }
                other => panic!("{other:?}"),
            }
        }
    }
    assert_eq!((began, ended), (1, 1));
    assert!(stayed > 50, "{stayed}");
    // It fell 0.5 m.
    assert!(hit < 1.1 * mass * (2.0f32 * 9.81 * 0.5).sqrt());
}

/// Games play a sound that fits the blow, so it has to be told in full,
/// whenever in a step it happens.
#[test]
fn the_first_report_of_a_hit_has_all_of_it() {
    for restitution in [0.0, 0.5] {
        for k in 0..20 {
            let height = 1.0 + 0.137 * k as f32;
            let mut world = world();
            ground(&mut world);
            let ball = Body::dynamic().position(Vec3::Y * (height + 0.2)).mass(2.0);
            let ball =
                add(&mut world, ball, common::ball(0.2).events(true).restitution(restitution));
            let hit = (0..90).find_map(|_| {
                world.step(STEP).unwrap();
                world.events().iter().find_map(|event| match event {
                    Event::ContactBegan(report) => Some(report.impulse),
                    _ => None,
                })
            });
            let expected = 2.0 * (1.0 + restitution) * (2.0f32 * 9.81 * height).sqrt();
            // Gravity adds up to a step.
            close(hit.unwrap(), expected, 0.06 * expected);
            assert!(velocity(&world, ball).y > restitution - 0.1);
        }
    }
}

#[test]
fn only_colliders_that_ask_report_contacts() {
    let mut world = world();
    ground(&mut world);
    add(&mut world, at(0.0, 0.2, 0.0), cuboid(0.2, 0.2, 0.2));
    for _ in 0..10 {
        world.step(STEP).unwrap();
        assert!(world.events().is_empty());
    }
    // The GPU tells only about those that ask.
    assert_eq!(world.contacts().count(), if on_gpu() { 0 } else { 1 });
}

#[test]
fn a_sensor_reports_who_comes_and_goes() {
    let mut world = world();
    let zone = add(
        &mut world,
        Body::fixed().position(Vec3::new(0.0, 5.0, 0.0)),
        cuboid(1.0, 0.5, 1.0).sensor(true),
    );
    let sensor = world.body(zone).unwrap().colliders().next().unwrap();
    let body = add(&mut world, at(0.0, 8.0, 0.0), ball(0.1));
    let visitor = world.body(body).unwrap().colliders().next().unwrap();
    let mut log = Vec::new();
    for step in 0..120 {
        world.step(STEP).unwrap();
        for event in world.events() {
            match *event {
                Event::SensorEntered { sensor: s, other, body: b } => {
                    assert_eq!((s, other, b), (sensor, visitor, body));
                    assert_eq!(world.inside(sensor), [visitor]);
                    log.push(('e', step));
                }
                Event::SensorLeft { .. } => log.push(('l', step)),
                ref other => panic!("{other:?}"),
            }
        }
    }
    assert_eq!(log.len(), 2);
    // It enters after falling 2.4 m and leaves after 3.6 m.
    let when = |fall: f32| (2.0 * fall / 9.81).sqrt() / STEP;
    close(log[0].1 as f32, when(2.4), 2.0);
    close(log[1].1 as f32, when(3.6), 2.0);
    // It didn't slow down.
    assert!(position(&world, body).y < 8.0 - 0.5 * 9.81 * 3.9);
}

#[test]
fn a_kinematic_body_sets_off_a_sensor() {
    let mut world = world();
    add(&mut world, Body::fixed(), cuboid(0.5, 0.5, 0.5).sensor(true));
    add(
        &mut world,
        Body::kinematic().position(Vec3::new(-2.0, 0.0, 0.0)).velocity(Vec3::new(2.0, 0.0, 0.0)),
        ball(0.1),
    );
    let mut count = 0;
    for _ in 0..180 {
        world.step(STEP).unwrap();
        count += world.events().len();
    }
    assert_eq!(count, 2);
}

#[test]
fn removing_the_support_wakes_what_rested_on_it() {
    let mut world = world();
    ground(&mut world);
    let table =
        add(&mut world, Body::fixed().position(Vec3::new(0.0, 1.0, 0.0)), cuboid(0.5, 0.1, 0.5));
    let boxes: Vec<_> = (0..3)
        .map(|k| add(&mut world, at(0.0, 1.3 + 0.4 * k as f32, 0.0), cuboid(0.2, 0.2, 0.2)))
        .collect();
    run(&mut world, 3.0);
    assert!(boxes.iter().all(|&body| world.body(body).unwrap().is_sleeping()));
    world.remove_body(table).unwrap();
    assert!(world.body(table).is_none());
    assert_eq!(world.set_velocity(table, Vec3::ZERO, Vec3::ZERO), Err(Error::Stale));
    run(&mut world, 3.0);
    close(position(&world, boxes[0]).y, 0.2, 0.01);
    // A new body in the same place has another name.
    let other = world.add_body(Body::fixed()).unwrap();
    assert_ne!(other, table);
}

#[test]
fn a_hit_wakes_a_whole_pile_and_nothing_else() {
    let mut world = world();
    ground(&mut world);
    let near: Vec<_> = (0..4)
        .map(|k| add(&mut world, at(0.0, 0.2 + 0.4 * k as f32, 0.0), cuboid(0.2, 0.2, 0.2)))
        .collect();
    let far = add(&mut world, at(9.0, 0.2, 0.0), cuboid(0.2, 0.2, 0.2));
    run(&mut world, 2.0);
    assert!(near.iter().chain([&far]).all(|&body| world.body(body).unwrap().is_sleeping()));
    add(&mut world, at(-2.0, 1.4, 0.0).velocity(Vec3::new(8.0, 0.0, 0.0)), ball(0.1));
    run(&mut world, 0.4);
    assert!(near.iter().all(|&body| !world.body(body).unwrap().is_sleeping()));
    assert!(world.body(far).unwrap().is_sleeping());
}

#[test]
fn filters_decide_who_touches() {
    let mut world = world();
    ground(&mut world);
    let ghosts = Filter { groups: 2, mask: 1 };
    let a = add(&mut world, at(0.0, 0.2, 0.0), cuboid(0.2, 0.2, 0.2).filter(ghosts));
    let b = add(&mut world, at(0.0, 0.2, 0.0), cuboid(0.2, 0.2, 0.2).filter(ghosts));
    run(&mut world, 1.0);
    // Both on the ground, one in the other.
    close(position(&world, a).distance(position(&world, b)), 0.0, 1.0e-3);
    close(position(&world, a).y, 0.2, 5.0e-3);
    let collider = world.body(a).unwrap().colliders().next().unwrap();
    world.set_filter(collider, Filter::ALL).unwrap();
    run(&mut world, 2.0);
    assert!(position(&world, a).distance(position(&world, b)) > 0.3);
}
