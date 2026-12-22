//! Ray casts against a generated terrain. See README.md.
use avian3d::prelude::{Collider, Physics, PhysicsPlugins, RigidBody};
use bevy::prelude::*;
use fidgets_physics::{
    Collider as Field, ColliderShape, GpuContext, RayQuery, RobotGpuContext, RobotWorld, Settings,
};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

/// Samples along each side of the terrain, and the metres between them.
const SIDE: usize = 257;
const SPACING: f32 = 2.;
const WIDTH: f32 = (SIDE - 1) as f32 * SPACING;

/// Rolling hills up to 12 m high, different along x and z so that swapping
/// the axes would show.
fn height(x: usize, z: usize) -> f32 {
    let (x, z) = (x as f32 * SPACING, z as f32 * SPACING);
    6. * (x * 0.031).sin() * (z * 0.043 + 1.).cos() + 4. * (z * 0.017).sin() + 2. * (x * 0.11).cos()
}

fn time<T>(name: &str, mut f: impl FnMut() -> T) {
    let start = Instant::now();
    let mut runs = 0;
    while start.elapsed() < Duration::from_millis(15) {
        black_box(f());
        runs += 1;
    }
    let runs = (runs / 3).max(1);
    let mut samples = [0.; 21];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..runs {
            black_box(f());
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / runs as f64;
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{name:20} {:9.3} us   p95 window {:9.3}",
        samples[10], samples[19]
    );
}

fn static_scene(collider: &Collider) {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        AssetPlugin::default(),
        bevy::mesh::MeshPlugin,
        PhysicsPlugins::default(),
    ));
    app.world_mut().spawn((RigidBody::Static, collider.clone()));
    app.finish();
    app.cleanup();
    app.update();
    let world = app.world_mut();
    let mut steps = 0;
    let dt = Duration::from_millis(50);
    let initial = world.resource::<Time<Physics>>().elapsed();
    time("Avian static tick", || {
        world.resource_mut::<Time>().advance_by(dt);
        world.run_schedule(FixedPostUpdate);
        steps += 1;
    });
    assert_eq!(
        world.resource::<Time<Physics>>().elapsed(),
        initial + dt * steps
    );
}

fn main() {
    let (gpu, adapter) = pollster::block_on(GpuContext::request()).unwrap();
    println!("{} {:?}", adapter.name, adapter.backend);
    let context = pollster::block_on(RobotGpuContext::new(&gpu)).unwrap();
    // Avian takes rows along x, and Fidgets takes rows along z.
    let rows = (0..SIDE)
        .map(|x| (0..SIDE).map(|z| height(x, z)).collect())
        .collect();
    let collider = Collider::heightfield(rows, Vec3::new(WIDTH, 1., WIDTH));
    let heights: Vec<_> = (0..SIDE * SIDE)
        .map(|i| height(i % SIDE, i / SIDE))
        .collect();
    let mut field = Field::new(
        None,
        ColliderShape::HeightField {
            rows: SIDE as u32,
            columns: SIDE as u32,
            spacing: [SPACING; 2],
            heights: heights.into(),
        },
    );
    field.center = [-WIDTH / 2., 0., -WIDTH / 2.];
    let mut world = RobotWorld::new(
        &context,
        Settings {
            dt: 0.05,
            gravity: [0., -9.81, 0.],
            ..default()
        },
        &[],
        &[field],
        &[],
        &[],
    )
    .unwrap();
    static_scene(&collider);
    let mut ticks = 0;
    time("Fidgets tick+snapshot", || {
        world.advance(1).unwrap();
        let s = world.snapshot().unwrap();
        ticks += 1;
        assert_eq!(s.state.completed_steps, ticks);
    });
    let cast = |ray: &RayQuery| {
        collider
            .cast_ray(
                Vec3::ZERO,
                Quat::IDENTITY,
                Vec3::from_array(ray.origin),
                Vec3::from_array(ray.direction),
                ray.max_distance,
                false,
            )
            .unwrap()
            .0
    };
    let pool = bevy::tasks::ComputeTaskPool::get();
    println!("Bevy compute workers: {}", pool.thread_num());
    let mut bench = |rays: &[RayQuery]| {
        let hits = world.raycast_batch(rays).unwrap();
        assert_eq!(hits.len(), rays.len());
        let mut error = 0.0_f32;
        for (ray, hit) in rays.iter().zip(hits) {
            error = error.max((cast(ray) - hit.unwrap().distance).abs());
        }
        println!("Max ray distance difference {error:.6} m");
        assert!(error < 0.001);
        time("Avian cast_ray", || {
            black_box(rays).iter().map(cast).collect::<Vec<_>>()
        });
        if rays.len() >= 1024 {
            let chunk = rays.len().div_ceil(pool.thread_num());
            time("Avian parallel", || {
                let mut distances = vec![0.; rays.len()];
                pool.scope(|scope| {
                    for (src, dst) in black_box(rays)
                        .chunks(chunk)
                        .zip(distances.chunks_mut(chunk))
                    {
                        scope.spawn(async move {
                            for (ray, out) in src.iter().zip(dst) {
                                *out = cast(ray);
                            }
                        });
                    }
                });
                distances
            });
        }
        time("Fidgets GPU", || {
            world.raycast_batch(black_box(rays)).unwrap()
        });
    };
    println!("One oblique ray");
    let direction = Vec3::new(0.12, -1., -0.7).normalize();
    bench(&[RayQuery::new([5., 40., 30.], direction.to_array(), 200.)]);

    // Spread evenly in angle and distance, away from the edges.
    for n in [1, 16, 1024, 4096] {
        println!("{n} vertical rays");
        let rays: Vec<_> = (0..n)
            .map(|i| {
                let p = Vec2::from_angle(i as f32 * 2.399963)
                    * (0.05 + 0.4 * (i % 53) as f32 / 53.)
                    * WIDTH;
                RayQuery::new([p.x, 100., p.y], [0., -1., 0.], 200.)
            })
            .collect();
        bench(&rays);
    }
}
