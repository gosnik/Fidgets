//! Queries, compared with geometry worked out by hand and by brute force.
mod common;
use common::*;

fn scene() -> (World, Vec<BodyHandle>) {
    let mut world = world();
    let bodies = vec![
        add(&mut world, Body::fixed().position(Vec3::new(0.0, -1.0, 0.0)), cuboid(20.0, 1.0, 20.0)),
        add(&mut world, at(3.0, 1.0, 0.0), ball(0.5)),
        add(
            &mut world,
            at(6.0, 1.0, 0.0),
            cuboid(0.5, 1.0, 0.5).filter(Filter { groups: 4, mask: u32::MAX }),
        ),
        add(
            &mut world,
            Body::fixed().position(Vec3::new(4.5, 1.0, 0.0)),
            cuboid(0.1, 1.0, 1.0).sensor(true),
        ),
    ];
    (world, bodies)
}

#[test]
fn rays_find_the_first_thing_in_their_way() {
    let (world, bodies) = scene();
    let filter = QueryFilter::default();
    let from = Vec3::new(0.0, 1.0, 0.0);
    // Without a step: the answer doesn't wait for one.
    let hit = world.cast_ray(from, Vec3::X, 100.0, &filter).unwrap().unwrap();
    assert_eq!(hit.body, bodies[1]);
    close(hit.distance, 2.5, 1.0e-5);
    assert!(
        hit.normal.distance(-Vec3::X) < 1.0e-5
            && hit.point.distance(Vec3::new(2.5, 1.0, 0.0)) < 1.0e-5
    );
    assert_eq!(world.cast_ray(from, Vec3::X, 2.4, &filter).unwrap(), None);
    assert_eq!(world.cast_ray(from, Vec3::Y, 100.0, &filter).unwrap(), None);
    let all = world
        .cast_ray_all(from, Vec3::X * 7.0, 100.0, &QueryFilter { sensors: true, ..filter })
        .unwrap();
    assert_eq!(
        all.iter().map(|hit| hit.body).collect::<Vec<_>>(),
        [bodies[1], bodies[3], bodies[2]]
    );
    let next =
        world.cast_ray(from, Vec3::X, 100.0, &QueryFilter::excluding(bodies[1])).unwrap().unwrap();
    assert_eq!(next.body, bodies[2]);
    let group = QueryFilter { filter: Filter { groups: 1, mask: 4 }, ..filter };
    assert_eq!(world.cast_ray(from, Vec3::X, 100.0, &group).unwrap().unwrap().body, bodies[2]);
    let accept = |name| world.collider_body(name) != Some(bodies[1]);
    let chosen = QueryFilter { accept: Some(&accept), ..filter };
    assert_eq!(world.cast_ray(from, Vec3::X, 100.0, &chosen).unwrap().unwrap().body, bodies[2]);
    assert!(world.cast_ray(from, Vec3::ZERO, 1.0, &filter).is_err());
}

#[test]
fn shapes_are_cast_until_they_touch() {
    let (world, bodies) = scene();
    let ball = Shape::ball(0.25).unwrap();
    let start = Pose::from_translation(Vec3::new(0.0, 1.3, 0.0));
    let hit =
        world.cast_shape(&ball, start, Vec3::X, 50.0, &QueryFilter::default()).unwrap().unwrap();
    assert_eq!(hit.body, bodies[1]);
    close(hit.distance, 3.0 - (0.75f32 * 0.75 - 0.09).sqrt(), 1.0e-3);
    let normal = Vec3::new(-(0.75f32 * 0.75 - 0.09).sqrt(), 0.3, 0.0) / 0.75;
    assert!(hit.normal.distance(normal) < 1.0e-2, "{}", hit.normal);
    assert!(hit.point.distance(Vec3::new(3.0, 1.0, 0.0) + 0.5 * normal) < 1.0e-2);
    let down =
        world.cast_shape(&ball, start, -Vec3::Y, 50.0, &QueryFilter::default()).unwrap().unwrap();
    close(down.distance, 1.05, 1.0e-3);
    // Sliding along the floor that it touches is not a hit.
    let floor = Pose::from_translation(Vec3::new(0.0, 0.25, 5.0));
    assert!(
        world.cast_shape(&ball, floor, Vec3::X, 10.0, &QueryFilter::default()).unwrap().is_none()
    );
}

#[test]
fn overlaps_and_closest_points() {
    let (world, bodies) = scene();
    let probe = Shape::cuboid(Vec3::new(1.4, 0.3, 0.3)).unwrap();
    let pose = Pose::from_translation(Vec3::new(4.3, 1.0, 0.0));
    let found = |sensors| {
        let filter = QueryFilter { sensors, ..QueryFilter::default() };
        let names = world.overlap(&probe, pose, &filter).unwrap();
        names.into_iter().map(|name| world.collider_body(name).unwrap()).collect::<Vec<_>>()
    };
    assert_eq!(found(false), [bodies[1], bodies[2]]);
    assert_eq!(found(true), [bodies[1], bodies[2], bodies[3]]);
    let hit = world
        .closest_point(Vec3::new(3.0, 3.0, 0.0), 10.0, &QueryFilter::default())
        .unwrap()
        .unwrap();
    assert_eq!((hit.body, hit.inside), (bodies[1], false));
    close(hit.distance, 1.5, 1.0e-4);
    assert!(hit.point.distance(Vec3::new(3.0, 1.5, 0.0)) < 1.0e-4);
    assert!(
        world
            .closest_point(Vec3::new(3.0, 3.0, 0.0), 1.4, &QueryFilter::default())
            .unwrap()
            .is_none()
    );
    let inside = world
        .closest_point(Vec3::new(3.1, 1.0, 0.0), 1.0, &QueryFilter::default())
        .unwrap()
        .unwrap();
    assert!(inside.inside && inside.distance == 0.0 && inside.body == bodies[1]);
}

#[test]
fn queries_follow_bodies_that_move() {
    let (mut world, bodies) = scene();
    let filter = QueryFilter::default();
    let up = Vec3::new(3.0, 50.0, 7.0);
    let below = |world: &World| world.cast_ray(up, -Vec3::Y, 100.0, &filter).unwrap().unwrap();
    assert_eq!(below(&world).body, bodies[0]);
    world.set_pose(bodies[1], Pose::from_translation(Vec3::new(3.0, 9.0, 7.0))).unwrap();
    assert_eq!(below(&world).body, bodies[1]);
    run(&mut world, 1.0);
    let hit = below(&world);
    assert_eq!(hit.body, bodies[1]);
    close(hit.point.y, position(&world, bodies[1]).y + 0.5, 1.0e-3);
    world.remove_body(bodies[1]).unwrap();
    assert_eq!(below(&world).body, bodies[0]);
}

#[test]
fn the_search_tree_misses_nothing() {
    let mut world = world();
    ground(&mut world);
    let mut random = 7u32;
    let mut next = || {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (random >> 8) as f32 / (1 << 24) as f32
    };
    for k in 0..300 {
        let place = at(10.0 * next(), 5.0 * next() + 0.5, 10.0 * next());
        add(&mut world, place, if k % 2 == 0 { ball(0.2) } else { cuboid(0.1, 0.3, 0.2) });
    }
    run(&mut world, 0.7);
    let mut hits = 0;
    for _ in 0..300 {
        let from = Vec3::new(10.0 * next(), 6.0 * next(), 10.0 * next());
        let along = (Vec3::new(next(), next(), next()) - 0.5).normalize();
        let found = world.cast_ray(from, along, 8.0, &QueryFilter::default()).unwrap();
        let mut best: Option<f32> = None;
        for (name, collider) in world.colliders() {
            let ray = parry3d::query::Ray::new(from, along);
            let pose = world.collider_pose(name).unwrap();
            if let Some(distance) = collider.shape.as_parry().cast_ray(&pose, &ray, 8.0, true) {
                best = Some(best.map_or(distance, |best| best.min(distance)));
            }
        }
        assert_eq!(found.is_some(), best.is_some());
        // Different routines, which round rays that graze a ball differently.
        close(found.map_or(0.0, |hit| hit.distance), best.unwrap_or(0.0), 1.0e-4);
        hits += u32::from(best.is_some());
    }
    assert!(hits > 100);
}
