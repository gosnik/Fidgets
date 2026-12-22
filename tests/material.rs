//! GPU material points against the scalar CPU solver, which matches the
//! archived C++, and against conservation laws.

use std::{collections::HashMap, sync::OnceLock};

use fidgets_physics::{
    cpu::{
        BodyDesc, CollisionFilter, MaterialSurface, Motion, MpmBody, MpmGrid, MpmMaterial,
        MpmPoint, MpmTarget, PhysicsWorld, Quat, Shape, StepFailure, SurfaceVertex, Vec3,
        WorldConfig,
    },
    GpuContext, MaterialSettings, MaterialSnapshot, MaterialTarget, MaterialWorld, Solid,
    StepError, SurfaceMesher, WorldStatus,
};

fn context() -> &'static GpuContext {
    static CONTEXT: OnceLock<GpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| pollster::block_on(GpuContext::request()).unwrap().0)
}

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const GRID: MpmGrid = MpmGrid { origin: Vec3::new(-1.5, -1.5, -0.6), size: [16; 3], spacing: 0.2 };

fn block([nx, ny, nz]: [u32; 3], base: Vec3, velocity: Vec3) -> Vec<MpmPoint> {
    (0..nx * ny * nz)
        .map(|index| {
            let cell = [index % nx, index / nx % ny, index / (nx * ny)].map(|i| i as f32 * 0.1);
            MpmPoint {
                position: base + Vec3::from(cell),
                velocity,
                rest_volume: 0.001,
                material: MpmMaterial {
                    shear_modulus: 800.0,
                    lame_lambda: 4500.0,
                    ..MpmMaterial::default()
                },
                ..MpmPoint::default()
            }
        })
        .collect()
}

fn floor() -> Solid {
    Solid { size: v(8.0, 8.0, 1.0), position: v(0.0, 0.0, -0.5), ..Solid::default() }
}

fn ready(world: &mut MaterialWorld) -> MaterialSnapshot {
    let snapshot = world.snapshot().unwrap();
    assert_eq!((snapshot.status, snapshot.failure), (WorldStatus::Ready, None));
    snapshot
}

fn worst(actual: &[MpmPoint], expected: &[MpmPoint]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual.iter().zip(expected).fold(0.0, |worst, (a, b)| {
        let strain = (0..3).map(|i| (a.strain.0[i] - b.strain.0[i]).length()).fold(0.0, f32::max);
        let affine = (0..3).map(|i| (a.affine.0[i] - b.affine.0[i]).length()).fold(0.0, f32::max);
        worst
            .max((a.position - b.position).length())
            .max(0.1 * (a.velocity - b.velocity).length())
            .max((a.volume_ratio - b.volume_ratio).abs())
            .max(strain)
            .max(0.01 * affine)
    })
}

#[test]
fn free_flight_and_deformation_match_the_cpu_solver() {
    let mut points = block([6, 5, 4], v(-0.2, -0.2, 0.5), v(0.3, -0.1, 0.4));
    for (index, point) in points.iter_mut().enumerate() {
        let phase = index as f32;
        point.velocity += v(phase.sin(), phase.cos(), (1.7 * phase).sin()) * 0.4;
        point.affine.0[0] = v(0.2, phase.sin(), -0.4);
        point.strain.0 = [v(1.1, 0.05, 0.0), v(0.05, 0.95, -0.03), v(0.0, -0.03, 1.02)];
        point.volume_ratio = 1.0 + 0.03 * phase.cos();
        point.mass = 1.0 + 0.2 * phase.sin();
    }
    let settings = MaterialSettings { dt: 1.0 / 960.0, damping: 0.4, ..Default::default() };
    let mut cpu = MpmBody::new(GRID, points.clone()).unwrap();
    let mut gpu = MaterialWorld::new(context(), settings, GRID, &points, &[]).unwrap();
    assert_eq!(gpu.timestep_limit(), cpu.timestep_limit());
    assert_eq!(gpu.snapshot().unwrap().points, points);
    gpu.advance(200).unwrap();
    for _ in 0..200 {
        cpu.step(settings.dt, settings.acceleration.into(), settings.damping).unwrap();
    }
    let snapshot = ready(&mut gpu);
    assert_eq!(snapshot.completed_steps, 200);
    let error = worst(&snapshot.points, cpu.points());
    assert!(error < 5.0e-5, "off by {error}");
}

#[test]
fn solids_and_targets_match_the_cpu_world() {
    let solids = [
        floor(),
        Solid {
            size: v(0.5, 0.5, 0.3),
            position: v(0.1, 0.0, 0.78),
            rotation: Quat::from_xyzw(0.1, 0.05, 0.0, 1.0).normalize(),
            velocity: v(0.0, 0.0, -0.3),
            angular_velocity: v(0.0, 0.0, 2.0),
            friction: 0.9,
            ..Solid::default()
        },
        Solid {
            shape: Shape::Sphere,
            size: Vec3::splat(0.4),
            position: v(-0.5, 0.0, 0.22),
            velocity: v(0.5, 0.0, 0.0),
            ..Solid::default()
        },
        // Ignored by the material.
        Solid { filter: CollisionFilter { mask: 0, ..Default::default() }, ..floor() },
    ];
    let points = block([6, 5, 4], v(-0.2, -0.2, 0.15), v(0.1, 0.0, -0.2));
    let settings = MaterialSettings { dt: 1.0 / 960.0, damping: 0.15, ..Default::default() };
    let config = WorldConfig {
        timestep: f64::from(settings.dt),
        gravity: settings.acceleration[2],
        damping: settings.damping,
        ..WorldConfig::default()
    };
    let mut cpu = PhysicsWorld::new(config).unwrap();
    for solid in &solids {
        cpu.create_body(&BodyDesc {
            shape: solid.shape,
            motion: Motion::Kinematic,
            size: solid.size,
            position: solid.position,
            rotation: solid.rotation,
            velocity: solid.velocity,
            angular_velocity: solid.angular_velocity,
            friction: solid.friction,
            filter: solid.filter,
            ..BodyDesc::default()
        })
        .unwrap();
    }
    let material = cpu.create_mpm(GRID, points.clone()).unwrap();
    let mut gpu = MaterialWorld::new(context(), settings, GRID, &points, &solids).unwrap();
    let position = v(-0.3, -0.3, 0.4);
    let target = MaterialTarget { position, frequency: 20.0, max_acceleration: 90.0 };
    gpu.set_target(7, Some(target)).unwrap();
    cpu.set_mpm_targets(&[MpmTarget {
        material,
        point: 7,
        position,
        frequency: target.frequency,
        max_acceleration: target.max_acceleration,
    }])
    .unwrap();
    let mut impulse = Vec3::ZERO;
    let mut moment = Vec3::ZERO;
    let sphere = cpu.bodies()[2];
    for _ in 0..300 {
        cpu.step().unwrap();
        assert_eq!(cpu.last_step_report().attempts, 1);
        for contact in cpu.mpm_contacts().iter().filter(|c| c.body == Some(sphere)) {
            impulse -= contact.grid_impulse;
            moment += contact.solid_angular_impulse;
        }
    }
    gpu.advance(300).unwrap();
    let snapshot = ready(&mut gpu);
    let error = worst(&snapshot.points, cpu.mpm(material).unwrap().points());
    assert!(error < 3.0e-4, "off by {error}");
    assert!(impulse.length() > 1.0);
    let reaction = snapshot.reactions[2];
    assert!((reaction.impulse - impulse).length() < 1.0e-3 * impulse.length());
    assert!((reaction.angular_impulse - moment).length() < 1.0e-3 * impulse.length());
    assert_eq!(snapshot.reactions[3].impulse, Vec3::ZERO);
    let statistics = cpu.mpm_statistics();
    assert_eq!(snapshot.contact_count as usize, cpu.mpm_contacts().len());
    let close = |a: f32, b: f64| (f64::from(a) - b).abs() < 1.0e-3 * (0.01 + b.abs());
    assert!(close(snapshot.dissipation, statistics.dissipation), "{statistics:?}");
    assert!(close(snapshot.boundary_work, statistics.boundary_work), "{statistics:?}");
}

fn totals(points: &[MpmPoint]) -> (Vec3, Vec3) {
    // APIC keeps part of the angular momentum in the affine field.
    let inertia = GRID.spacing * GRID.spacing / 4.0;
    points.iter().fold((Vec3::ZERO, Vec3::ZERO), |(linear, angular), p| {
        let momentum = p.velocity * p.mass;
        let a = &p.affine.0;
        let spin = v(a[2].y - a[1].z, a[0].z - a[2].x, a[1].x - a[0].y) * (inertia * p.mass);
        (linear + momentum, angular + p.position.cross(momentum) + spin)
    })
}

#[test]
fn a_free_body_keeps_its_momentum_and_a_floor_takes_the_rest() {
    let mut points = block([6, 6, 6], v(-0.25, -0.25, 0.8), v(0.2, 0.1, 0.0));
    for point in &mut points {
        // Spins about Z.
        let (x, y) = (point.position.x, point.position.y);
        point.velocity += v(-y, x, 0.0) * 3.0;
        point.affine.0 = [v(0.0, -3.0, 0.0), v(3.0, 0.0, 0.0), Vec3::ZERO];
    }
    let settings =
        MaterialSettings { dt: 1.0 / 960.0, acceleration: [0.0; 3], ..Default::default() };
    let mut world = MaterialWorld::new(context(), settings, GRID, &points, &[]).unwrap();
    let before = totals(&points);
    world.advance(400).unwrap();
    let after = totals(&ready(&mut world).points);
    let mass: f32 = points.iter().map(|p| p.mass).sum();
    assert!(before.1.z > 10.0);
    assert!((after.0 - before.0).length() < 1.0e-4 * mass, "{before:?} {after:?}");
    assert!((after.1 - before.1).length() < 1.0e-3 * before.1.length(), "{before:?} {after:?}");

    let settings = MaterialSettings { dt: 1.0 / 960.0, ..Default::default() };
    let points = block([6, 6, 3], v(-0.25, -0.25, 0.2), v(0.5, 0.0, 0.0));
    let mass: f32 = points.iter().map(|p| p.mass).sum();
    let start = totals(&points).0;
    let mut world = MaterialWorld::new(context(), settings, GRID, &points, &[floor()]).unwrap();
    world.advance(960).unwrap();
    let snapshot = ready(&mut world);
    let end = totals(&snapshot.points).0;
    let gravity = Vec3::from(settings.acceleration) * mass;
    let missing = start + gravity - end - snapshot.reactions[0].impulse;
    assert!(missing.length() < 1.0e-3 * gravity.length(), "{missing}");
    // The slab came to rest on the floor.
    assert!((snapshot.reactions[0].impulse.z - gravity.z).abs() < 0.05 * -gravity.z);
}

#[test]
fn steps_beyond_the_limits_are_refused_or_divided() {
    let points = block([4, 4, 4], v(-0.2, -0.2, 0.3), Vec3::ZERO);
    let settings = MaterialSettings { dt: 1.0 / 30.0, ..Default::default() };
    let mut world = MaterialWorld::new(context(), settings, GRID, &points, &[]).unwrap();
    assert!(settings.dt > world.timestep_limit());
    assert!(world.advance(1).is_err() && world.step(0).is_err());
    let report = world.step(4).unwrap();
    assert!(report.subdivision_level >= 1);
    let fallen = ready(&mut world);
    let speed = fallen.points[0].velocity.z;
    assert!((speed + 4.0 / 30.0).abs() < 1.0e-4, "{speed}");

    // Too fast for a quarter of a cell per step.
    let fast = block([4, 4, 4], v(-0.2, -0.2, 0.3), v(30.0, 0.0, 0.0));
    let settings = MaterialSettings { dt: 1.0 / 480.0, ..Default::default() };
    let mut world = MaterialWorld::new(context(), settings, GRID, &fast, &[]).unwrap();
    world.advance(2).unwrap();
    let rejected = world.snapshot().unwrap();
    assert_eq!((rejected.status, rejected.completed_steps), (WorldStatus::Rejected, 0));
    assert_eq!(rejected.failure, Some(StepFailure::MaterialStability));
    assert_eq!(rejected.points, fast);
    world.resume();
    let Err(StepError::Rejected { failure, .. }) = world.step(0) else { panic!("accepted") };
    assert_eq!(failure, StepFailure::MaterialStability);
    let report = world.step(3).unwrap();
    assert_eq!((report.attempts, report.subdivision_level), (2, 1));
    let moved = ready(&mut world).points[0].position.x - fast[0].position.x;
    assert!((moved - 30.0 / 480.0).abs() < 1.0e-4);
    world.reset();
    assert_eq!(ready(&mut world).points, fast);
}

#[test]
fn invalid_material_worlds_are_refused() {
    let points = block([2, 2, 2], v(0.0, 0.0, 0.3), Vec3::ZERO);
    let new = |settings, points: &[MpmPoint], solids: &[Solid]| {
        MaterialWorld::new(context(), settings, GRID, points, solids)
    };
    let settings = MaterialSettings::default();
    assert!(new(MaterialSettings { dt: 0.0, ..settings }, &points, &[]).is_err());
    let mut outside = points.clone();
    outside[3].position.x = 9.0;
    assert!(new(settings, &outside, &[]).is_err());
    assert!(new(settings, &points, &[Solid { size: Vec3::ZERO, ..floor() }]).is_err());
    let mut world = new(settings, &points, &[]).unwrap();
    let target = MaterialTarget { position: Vec3::ZERO, frequency: 5.0, max_acceleration: 9.0 };
    assert!(world.set_target(8, Some(target)).is_err());
    assert!(world.set_target(0, Some(MaterialTarget { frequency: -1.0, ..target })).is_err());
    assert!(world.set_solid(0, floor()).is_err());
    let mut empty = new(settings, &[], &[]).unwrap();
    empty.advance(3).unwrap();
    assert_eq!(ready(&mut empty).completed_steps, 3);
}

/// Edges with their directed uses, enclosed volume and area.
fn topology(surface: &[SurfaceVertex]) -> (HashMap<[[u32; 3]; 2], i32>, f32, f32) {
    let mut edges = HashMap::new();
    let (mut volume, mut area) = (0.0, 0.0);
    let key = |p: Vec3| p.to_array().map(|x| (x + 0.0).to_bits());
    for triangle in surface.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|i| triangle[i].position);
        volume += a.dot(b.cross(c)) / 6.0;
        area += 0.5 * (b - a).cross(c - a).length();
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let (from, to) = (key(from), key(to));
            if from == to {
                continue;
            }
            let (pair, sign) = if from < to { ([from, to], 1) } else { ([to, from], -1) };
            *edges.entry(pair).or_insert(0) += sign;
        }
    }
    (edges, volume, area)
}

#[test]
fn the_surface_is_closed_and_follows_the_kernel() {
    // The level set of a single point is a sphere of a known radius.
    let settings = MaterialSettings::default();
    let center = v(0.013, -0.027, 0.4);
    let point = MpmPoint { position: center, rest_volume: 0.1, ..MpmPoint::default() };
    let mut world = MaterialWorld::new(context(), settings, GRID, &[point], &[]).unwrap();
    let grid = MpmGrid { origin: v(-0.7, -0.7, -0.3), size: [57; 3], spacing: 0.025 };
    let surface = MaterialSurface { grid, radius: 0.2, level: 5.0 };
    let peak = 315.0 / (64.0 * std::f32::consts::PI * 0.2f32.powi(3)) * 0.1;
    let radius = 0.2 * (1.0 - (surface.level / peak).cbrt()).sqrt();
    let mut mesher = SurfaceMesher::new(&world, surface, 20_000).unwrap();
    mesher.update();
    let sphere = mesher.snapshot().unwrap();
    assert!(sphere.len() > 1000);
    for vertex in &sphere {
        let arm = vertex.position - center;
        assert!((arm.length() - radius).abs() < 0.15 * grid.spacing, "{} {radius}", arm.length());
        assert!(vertex.normal.dot(arm / arm.length()) > 0.999);
    }
    let (edges, volume, _) = topology(&sphere);
    assert!(edges.values().all(|&uses| uses == 0));
    let ball = 4.0 / 3.0 * std::f32::consts::PI * radius.powi(3);
    assert!((volume - ball).abs() < 0.03 * ball, "{volume} {ball}");

    // A falling block, against the CPU version.
    world = MaterialWorld::new(
        context(),
        MaterialSettings { dt: 1.0 / 960.0, ..settings },
        GRID,
        &block([8, 7, 5], v(-0.35, -0.3, 0.1), Vec3::ZERO),
        &[floor()],
    )
    .unwrap();
    world.advance(400).unwrap();
    let grid = MpmGrid { origin: v(-1.0, -1.0, -0.4), size: [41, 41, 33], spacing: 0.05 };
    let surface = MaterialSurface { grid, radius: 0.2, level: 0.4 };
    let mut mesher = SurfaceMesher::new(&world, surface, 40_000).unwrap();
    mesher.update();
    let actual = mesher.snapshot().unwrap();
    let points = ready(&mut world).points;
    let expected = surface.extract(&points).unwrap();
    let (edges, volume, area) = topology(&actual);
    assert!(edges.values().all(|&uses| uses == 0));
    let (_, cpu_volume, cpu_area) = topology(&expected);
    assert!((volume - cpu_volume).abs() < 1.0e-3 * volume, "{volume} {cpu_volume}");
    assert!((area - cpu_area).abs() < 1.0e-3 * area, "{area} {cpu_area}");
    let filled: f32 = points.iter().map(|p| p.rest_volume * p.volume_ratio).sum();
    assert!((volume - filled).abs() < 0.25 * filled, "{volume} {filled}");

    // Without enough room there is an error and nothing to draw.
    let mut small = SurfaceMesher::new(&world, surface, 10).unwrap();
    small.update();
    assert!(small.snapshot().is_err());
    assert!(SurfaceMesher::new(&world, MaterialSurface { radius: 0.0, ..surface }, 10).is_err());
}
