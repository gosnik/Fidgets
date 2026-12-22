#![allow(dead_code)]
pub use fidgets::*;
use std::sync::Arc;

pub const STEP: f32 = 1.0 / 60.0;

pub fn world() -> World {
    make(Settings::default())
}

/// A world, on the GPU if the environment asks for it. The same tests have to
/// pass there.
pub fn make(settings: Settings) -> World {
    #[allow(unused_mut)]
    let mut world = World::new(settings).unwrap();
    #[cfg(feature = "gpu")]
    if on_gpu() {
        let (device, queue, pipelines) = gpu();
        let options = GpuOptions { processor: Processor::Gpu, wait: true, delay: None };
        world.use_gpu(device, queue, pipelines, options).unwrap();
    }
    world
}

pub fn on_gpu() -> bool {
    cfg!(feature = "gpu") && std::env::var_os("FIDGETS_TEST_GPU").is_some()
}

#[cfg(feature = "gpu")]
pub fn gpu() -> &'static (wgpu::Device, wgpu::Queue, Arc<fidgets::gpu::Pipelines>) {
    static GPU: std::sync::OnceLock<(wgpu::Device, wgpu::Queue, Arc<fidgets::gpu::Pipelines>)> =
        std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let (device, queue) = pollster::block_on(fidgets::gpu::request_device()).unwrap();
        let pipelines = Arc::new(fidgets::gpu::Pipelines::new(&device));
        (device, queue, pipelines)
    })
}

pub fn floating() -> World {
    make(Settings { gravity: Vec3::ZERO, ..Settings::default() })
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

/// The ball or line within a round shape, and how far around it the shape goes.
fn core(shape: &Shape) -> Option<(Arc<dyn parry3d::shape::Shape>, f32)> {
    let shape = shape.as_parry();
    if let Some(ball) = shape.as_ball() {
        let core = 0.01 * ball.radius;
        return Some((Arc::new(parry3d::shape::Ball::new(core)), ball.radius - core));
    }
    let capsule = shape.as_capsule()?;
    Some((Arc::new(capsule.segment), capsule.radius))
}

/// How deep two shapes are in each other, or zero.
///
/// What parry's `contact` tells about round shapes can be 2 cm too much, so
/// theirs comes from the distance of what is within them.
pub fn overlap(pose: &Pose, shape: &Shape, other_pose: &Pose, other: &Shape) -> f32 {
    let (one, two) = (core(shape), core(other));
    let reach = one.as_ref().map_or(0.0, |one| one.1) + two.as_ref().map_or(0.0, |two| two.1);
    let bare = [
        one.as_ref().map_or(&**shape.as_parry(), |one| &*one.0),
        two.as_ref().map_or(&**other.as_parry(), |two| &*two.0),
    ];
    if reach > 0.0 {
        let far = parry3d::query::distance(pose, bare[0], other_pose, bare[1]).unwrap().distance;
        if far > 0.0 {
            return (reach - far).max(0.0);
        }
    }
    let (one, two) = (&**shape.as_parry(), &**other.as_parry());
    let found = parry3d::query::contact(pose, one, other_pose, two, 0.0).unwrap();
    found.map_or(0.0, |found| -found.dist).max(reach)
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
            deepest = deepest.max(overlap(pose, shape, other_pose, other));
        }
    }
    deepest
}
