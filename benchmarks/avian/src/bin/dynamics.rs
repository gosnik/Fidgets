//! Fixed-tick crossover benchmark against Avian. See dynamics.md.
use avian3d::prelude::*;
use bevy::prelude::*;
use fidgets_physics as f;
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

const SUB: u32 = 6;
const DT: Duration = Duration::from_millis(50);
const WARM: usize = 6;
const SAMPLES: usize = 31;
const STEP: f::Settings = f::Settings {
    dt: 1. / 120.,
    gravity: [0., -9.81, 0.],
    iterations: 8,
};
const R: f32 = 0.15;
const LINK: f32 = 0.1;
const DAMPING: f32 = 1.5;
const COMPLIANCE: f32 = 0.0001;

#[derive(Clone, Copy, Debug)]
enum Case {
    Boxes(usize),
    Debris(usize),
    Chains(usize, usize),
}
use Case::*;

impl Case {
    fn positions(self) -> Vec<Vec3> {
        match self {
            Boxes(n) | Debris(n) => (0..n)
                .map(|i| {
                    let layers = if matches!(self, Boxes(_)) { 2 } else { 1 };
                    let col = i / layers;
                    let (columns, origin) = if n > 12288 { (192, -75.) } else { (64, 0.) };
                    Vec3::new(
                        origin + (col % columns) as f32 * 0.8,
                        R + 0.08 + (i % layers) as f32 * 2.05 * R,
                        origin + (col / columns) as f32 * 0.8,
                    )
                })
                .collect(),
            Chains(n, len) => (0..n * len)
                .map(|i| Vec3::new((i % len) as f32 * LINK, 2., (i / len) as f32))
                .collect(),
        }
    }

    fn avian(self) -> (App, Vec<Entity>) {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            AssetPlugin::default(),
            bevy::mesh::MeshPlugin,
            PhysicsPlugins::default(),
        ))
        .insert_resource(Gravity(Vec3::from_array(STEP.gravity)))
        .insert_resource(SubstepCount(SUB))
        .insert_resource(Time::<Fixed>::from_duration(DT));
        let mut ids = Vec::new();
        let world = app.world_mut();
        if !matches!(self, Chains(..)) {
            world.spawn((
                RigidBody::Static,
                Collider::cuboid(200., 1., 200.),
                Transform::from_xyz(0., -0.5, 0.),
                Friction::new(if matches!(self, Boxes(_)) { 0.0 } else { 0.5 }),
                Restitution::ZERO,
                CollisionLayers::from_bits(1, 2),
            ));
        }
        for (i, p) in self.positions().into_iter().enumerate() {
            let mut e = world.spawn((Transform::from_translation(p), SleepingDisabled));
            match self {
                Boxes(_) | Debris(_) => {
                    let boxes = matches!(self, Boxes(_));
                    let shape = if boxes {
                        Collider::cuboid(2. * R, 2. * R, 2. * R)
                    } else {
                        Collider::sphere(R)
                    };
                    let volume = if boxes {
                        (2. * R).powi(3)
                    } else {
                        4. * std::f32::consts::PI * R.powi(3) / 3.
                    };
                    e.insert((
                        RigidBody::Dynamic,
                        shape,
                        ColliderDensity(1. / volume),
                        Friction::new(if matches!(self, Boxes(_)) { 0.0 } else { 0.5 }),
                        Restitution::ZERO,
                        LinearVelocity(Vec3::X * 1.5),
                        CollisionLayers::from_bits(2, if boxes { 3 } else { 1 }),
                    ));
                }
                Chains(_, len) => {
                    let pin = i % len == 0 || i % len == len - 1;
                    e.insert((
                        if pin {
                            RigidBody::Static
                        } else {
                            RigidBody::Dynamic
                        },
                        Mass(1.),
                        AngularInertia::new(Vec3::ONE),
                        // Match Fidgets' exponential decay with Avian's implicit damping.
                        LinearDamping((DAMPING * STEP.dt).exp_m1() / STEP.dt),
                    ));
                }
            }
            let id = e.id();
            if let Chains(_, len) = self
                && i % len != 0
            {
                world.spawn(
                    DistanceJoint::new(ids[i - 1], id)
                        .with_limits(LINK, LINK)
                        .with_compliance(COMPLIANCE),
                );
            }
            ids.push(id);
        }
        app.finish();
        app.cleanup();
        app.update();
        (app, ids)
    }

    fn fidgets(self, gpu: &f::GpuContext, robot: &f::RobotGpuContext) -> Sim {
        let pos = self.positions();
        match self {
            Chains(_, len) => Sim::Ropes(
                pos.chunks(len)
                    .map(|chunk| {
                        let particles: Vec<_> = chunk
                            .iter()
                            .enumerate()
                            .map(|(i, p)| f::ChainParticle {
                                position: p.to_array(),
                                inverse_mass: if i == 0 || i == len - 1 { 0. } else { 1. },
                                velocity: [0.; 3],
                            })
                            .collect();
                        f::XpbdChain::new(
                            gpu,
                            f::ChainSettings {
                                step: f::Settings {
                                    iterations: 1,
                                    ..STEP
                                },
                                rest_length: LINK,
                                compliance: COMPLIANCE,
                                damping: DAMPING,
                            },
                            &particles,
                        )
                        .unwrap()
                    })
                    .collect(),
            ),
            Boxes(_) | Debris(_) => {
                let mut bodies: Vec<_> = pos
                    .iter()
                    .map(|p| f::Body {
                        linear_velocity: [1.5, 0., 0.],
                        ..f::Body::sphere(p.to_array(), R, 1.)
                    })
                    .collect();
                if matches!(self, Debris(_)) {
                    return Sim::Balls(
                        f::GpuWorld::new(
                            gpu,
                            STEP,
                            &bodies,
                            &[f::Plane {
                                normal: [0., 1., 0.],
                                offset: 0.,
                                friction: 0.5,
                            }],
                        )
                        .unwrap(),
                    );
                }
                let mut floor = f::Collider::new(
                    None,
                    f::ColliderShape::Box {
                        half_extents: [100., 0.5, 100.],
                    },
                );
                floor.center = [0., -0.5, 0.];

                let mut colliders = vec![floor];
                for (i, b) in bodies.iter_mut().enumerate() {
                    b.principal_inertia = [2. * R * R / 3.; 3];
                    b.radius = R * 3f32.sqrt();
                    colliders.push(f::Collider::new(
                        Some(i),
                        f::ColliderShape::Box {
                            half_extents: [R; 3],
                        },
                    ));
                }
                for c in &mut colliders {
                    c.friction = 0.;
                }
                Sim::Cubes(Box::new(
                    f::RobotWorld::from_scene(
                        robot,
                        &f::RobotScene {
                            settings: STEP,
                            bodies: &bodies,
                            colliders: &colliders,
                            pair_capacity: bodies.len() * 4,
                            ..default()
                        },
                    )
                    .unwrap(),
                ))
            }
        }
    }
}

enum Sim {
    Cubes(Box<f::RobotWorld>),
    Balls(f::GpuWorld),
    Ropes(Vec<f::XpbdChain>),
}
impl Sim {
    fn advance(&mut self, read: bool, expected: u32) {
        match self {
            Self::Cubes(w) if read => {
                let s = w.advance_and_snapshot(SUB).unwrap();
                assert_eq!(s.state.completed_steps, expected);
                black_box(s);
            }
            Self::Cubes(w) => w.advance(SUB).unwrap(),
            Self::Balls(w) => {
                w.advance(SUB).unwrap();
                if read {
                    let s = w.snapshot().unwrap();
                    assert_eq!(s.completed_steps, expected);
                    black_box(s);
                }
            }
            Self::Ropes(chains) => {
                for w in chains.iter_mut() {
                    w.advance(SUB).unwrap();
                }
                if read {
                    for w in chains {
                        let s = w.snapshot().unwrap();
                        assert_eq!(s.completed_steps, expected);
                        black_box(s);
                    }
                }
            }
        }
    }

    fn check(&mut self) -> Vec<Vec3> {
        let check = |status, steps| {
            assert_eq!(status, f::WorldStatus::Ready);
            assert_eq!(steps, ((WARM + SAMPLES) as u32) * SUB);
        };
        let s = match self {
            Self::Cubes(w) => w.snapshot().unwrap().state,
            Self::Balls(w) => w.snapshot().unwrap(),
            Self::Ropes(chains) => {
                let mut all = vec![];
                for w in chains {
                    let s = w.snapshot().unwrap();
                    check(s.status, s.completed_steps);
                    all.extend(s.particles.iter().map(|p| Vec3::from_array(p.position)));
                }
                return all;
            }
        };
        check(s.status, s.completed_steps);
        s.bodies
            .iter()
            .map(|b| Vec3::from_array(b.position))
            .collect()
    }
}

fn measure(mut run: impl FnMut(u32)) -> f64 {
    let mut times = Vec::new();
    for i in 1..=WARM + SAMPLES {
        let start = Instant::now();
        run(i as u32);
        if i > WARM {
            times.push(start.elapsed().as_secs_f64() * 1e6);
        }
    }
    times.sort_by(f64::total_cmp);
    times[SAMPLES / 2]
}

async fn init() -> (wgpu::Device, f::GpuContext, f::RobotGpuContext) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.flags
        .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    let instance = wgpu::Instance::new(desc.with_env());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            apply_limit_buckets: false,
            ..Default::default()
        })
        .await
        .unwrap();
    eprintln!(
        "{} {:?}",
        adapter.get_info().name,
        adapter.get_info().backend
    );
    let (device, queue) = adapter.request_device(&Default::default()).await.unwrap();
    let gpu = f::GpuContext::from_device(&device, &queue).await.unwrap();
    let robot = f::RobotGpuContext::new(&gpu).await.unwrap();
    (device, gpu, robot)
}

fn main() {
    let (device, gpu, robot) = pollster::block_on(init());
    println!(
        "case,n,particles_per_chain,avian_us,resident_us,streamed_us,readback_us,avian_mean_y,fidgets_mean_y,max_position_diff_m"
    );
    let cases = [
        1, 16, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
    ]
    .into_iter()
    .map(Boxes)
    .chain(
        [1, 2, 4, 8, 16, 64, 256, 1024, 4096]
            .into_iter()
            .map(Debris),
    )
    .chain(
        [3, 4, 8, 16, 33, 64, 128, 256]
            .into_iter()
            .map(|l| Chains(1, l)),
    )
    .chain(
        [2, 3, 4, 5, 6, 8, 12, 16, 32, 64, 128]
            .into_iter()
            .map(|n| Chains(n, 33)),
    );
    let selection = std::env::args().nth(1);
    let large = [16384, 24576, 32768, 49152, 65536].into_iter().map(Boxes);
    let cases: Vec<_> = match selection.as_deref() {
        Some("--extended") => large.collect(),
        Some("--chains") => cases.filter(|case| matches!(case, Chains(..))).collect(),
        Some("--debris") => cases.filter(|case| matches!(case, Debris(_))).collect(),
        None => cases.collect(),
        _ => panic!("expected --extended, --chains or --debris"),
    };
    for case in cases {
        let (label, n, len) = match case {
            Boxes(n) => ("boxes", n, 0),
            Debris(n) => ("debris", n, 0),
            Chains(n, l) => ("chains", n, l),
        };
        // Each mode starts from the same scene. Never reuse an advanced world.
        let (mut app, ids) = case.avian();
        let world = app.world_mut();
        let initial = world.resource::<Time<Physics>>().elapsed();
        let cpu = measure(|_| {
            world.resource_mut::<Time>().advance_by(DT);
            world.run_schedule(FixedPostUpdate);
        });
        assert_eq!(
            world.resource::<Time<Physics>>().elapsed(),
            initial + DT * ((WARM + SAMPLES) as u32)
        );
        let avian: Vec<_> = ids
            .iter()
            .map(|&id| world.get::<Position>(id).unwrap().0)
            .collect();
        drop(app);
        let run = |read| {
            let mut sim = case.fidgets(&gpu, &robot);
            let us = measure(|tick| {
                sim.advance(read, tick * SUB);
                if !read {
                    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                }
            });
            (us, sim.check())
        };
        let (resident, poses) = run(false);
        // Retain the per-tick submission pattern. Drain the queue on both
        // sides of the window so the throughput figure includes GPU execution.
        let mut sim = case.fidgets(&gpu, &robot);
        for _ in 0..WARM {
            sim.advance(false, 0);
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let start = Instant::now();
        for _ in 0..SAMPLES {
            sim.advance(false, 0);
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let streamed = start.elapsed().as_secs_f64() * 1e6 / SAMPLES as f64;
        let stream_poses = sim.check();
        drop(sim);
        let (readback, read) = run(true);
        let mean = |v: &[Vec3]| v.iter().map(|p| p.y).sum::<f32>() / v.len() as f32;
        let diff = |a: &[Vec3], b: &[Vec3]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(a, b)| {
                    assert!(a.is_finite() && b.is_finite());
                    a.distance(*b)
                })
                .fold(0., f32::max)
        };
        assert!(diff(&avian, &poses) < 0.1, "motion diverged in {case:?}");
        assert!(diff(&read, &poses) < 0.001 && diff(&stream_poses, &poses) < 0.001);
        println!(
            "{label},{n},{len},{cpu:.2},{resident:.2},{streamed:.2},{readback:.2},{:.5},{:.5},{:.5}",
            mean(&avian),
            mean(&poses),
            diff(&avian, &poses)
        );
    }
}
