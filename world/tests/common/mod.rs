#![allow(dead_code)]
pub use fidgets::*;

pub const STEP: f32 = 1.0 / 60.0;

pub fn world() -> World {
    World::new(Settings::default()).unwrap()
}

pub fn floating() -> World {
    World::new(Settings { gravity: Vec3::ZERO, ..Settings::default() }).unwrap()
}

pub fn cuboid(x: f32, y: f32, z: f32) -> Collider {
    Collider::new(Shape::cuboid(Vec3::new(x, y, z)).unwrap())
}

pub fn ball(radius: f32) -> Collider {
    Collider::new(Shape::ball(radius).unwrap())
}

pub fn ground(world: &mut World) -> BodyHandle {
    add(world, Body::fixed().position(Vec3::new(0.0, -0.5, 0.0)), cuboid(50.0, 0.5, 50.0))
}

pub fn add(world: &mut World, body: Body, collider: Collider) -> BodyHandle {
    let body = world.add_body(body).unwrap();
    world.add_collider(body, collider).unwrap();
    body
}

pub fn at(x: f32, y: f32, z: f32) -> Body {
    Body::dynamic().position(Vec3::new(x, y, z))
}

pub fn run(world: &mut World, seconds: f32) {
    for _ in 0..(seconds / STEP).round() as u32 {
        world.step(STEP).unwrap();
    }
}

pub fn position(world: &World, body: BodyHandle) -> Vec3 {
    world.body(body).unwrap().pose().translation
}

pub fn velocity(world: &World, body: BodyHandle) -> Vec3 {
    world.body(body).unwrap().velocity()
}

#[track_caller]
pub fn close(found: f32, wanted: f32, within: f32) {
    assert!((found - wanted).abs() <= within, "found {found}, wanted {wanted} within {within}");
}

/// Angular momentum about the center of mass, and kinetic energy.
pub fn momentum_and_energy(world: &World, body: BodyHandle) -> (Vec3, f32) {
    let state = world.body(body).unwrap();
    let turn = Mat3::from_quat(state.pose().rotation);
    let momentum = turn * state.inertia() * turn.transpose() * state.spin();
    (
        momentum,
        0.5 * (momentum.dot(state.spin()) + state.mass() * state.velocity().length_squared()),
    )
}

/// How deep the two colliders that overlap most are in each other.
pub fn deepest_overlap(world: &World) -> f32 {
    let all: Vec<_> = world
        .colliders()
        .map(|(name, state)| (world.collider_pose(name).unwrap(), state.shape.clone()))
        .collect();
    let mut deepest = 0.0f32;
    for (at, (pose, shape)) in all.iter().enumerate() {
        for (other_pose, other) in &all[at + 1..] {
            let found = parry3d::query::contact(
                pose,
                &**shape.as_parry(),
                other_pose,
                &**other.as_parry(),
                0.0,
            )
            .unwrap();
            deepest = found.map_or(deepest, |found| deepest.max(-found.dist));
        }
    }
    deepest
}
