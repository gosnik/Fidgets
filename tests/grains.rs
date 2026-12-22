//! GPU grains against the scalar CPU world, which matches the archived C++,
//! and against analytic results and conservation laws.

use std::{collections::HashMap, sync::OnceLock};

use fidgets_physics::{
    cpu::{
        BodyDesc, CollisionFilter, GrainDesc, GrainLimits, GrainMaterial, GrainTarget, Motion,
        PhysicsWorld, Quat, Shape, StepFailure, Vec3, WorldConfig,
    },
    GpuContext, GrainLoad, GrainPartner, GrainSettings, GrainSnapshot, GrainSolid, GrainWorld,
    WorldStatus,
};

fn context() -> &'static GpuContext {
    static CONTEXT: OnceLock<GpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| pollster::block_on(GpuContext::request()).unwrap().0)
}

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const STIFF: GrainMaterial = GrainMaterial {
    normal_stiffness: 20000.0,
    tangent_stiffness: 8000.0,
    normal_damping: 4.0,
    tangent_damping: 2.0,
    friction: 0.5,
};

const ELASTIC: GrainMaterial = GrainMaterial { normal_damping: 0.0, tangent_damping: 0.0, ..STIFF };

fn grain(position: Vec3, radius: f32) -> GrainDesc {
    GrainDesc { position, radius, material: STIFF, ..GrainDesc::default() }
}

fn settings(grains: u32) -> GrainSettings {
    let limits = GrainLimits { grains, contacts: 16 * grains.max(64), ..GrainLimits::default() };
    GrainSettings { dt: 1.0 / 7680.0, limits, ..GrainSettings::default() }
}

fn floating(grains: u32) -> GrainSettings {
    GrainSettings { gravity: [0.0; 3], ..settings(grains) }
}

fn floor() -> GrainSolid {
    GrainSolid { size: v(8.0, 8.0, 1.0), position: v(0.0, 0.0, -0.5), ..GrainSolid::default() }
}

fn pile([nx, ny, nz]: [u32; 3], base: Vec3) -> Vec<GrainDesc> {
    (0..nx * ny * nz)
        .map(|index| {
            let [x, y, z] = [index % nx, index / nx % ny, index / (nx * ny)];
            let radius = 0.05 + 0.005 * ((x + 2 * y + z) % 3) as f32;
            let [x, y, z] = [x, y, z].map(|i| i as f32);
            grain(base + v(x * 0.115 + z * 0.02, y * 0.115 - z * 0.015, z * 0.112), radius)
        })
        .collect()
}

fn ready(world: &mut GrainWorld) -> GrainSnapshot {
    let snapshot = world.snapshot(true).unwrap();
    assert_eq!((snapshot.status, snapshot.failure), (WorldStatus::Ready, None));
    snapshot
}

/// Run both solvers and compare states, contacts and energy.
fn compare(
    name: &str,
    solids: &[GrainSolid],
    grains: &[GrainDesc],
    load: Option<GrainLoad>,
    steps: u32,
    tolerance: f32,
) {
    let mut settings = settings(grains.len() as u32);
    settings.damping = 0.3;
    let config = WorldConfig {
        timestep: f64::from(settings.dt),
        gravity: settings.gravity[2],
        damping: settings.damping,
        ..WorldConfig::default()
    };
    let mut cpu = PhysicsWorld::new(config).unwrap();
    for solid in solids {
        let still = solid.velocity == Vec3::ZERO && solid.angular_velocity == Vec3::ZERO;
        cpu.create_body(&BodyDesc {
            shape: solid.shape,
            motion: if still { Motion::Fixed } else { Motion::Kinematic },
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
    let ids: Vec<_> = grains.iter().map(|desc| cpu.create_grain(desc).unwrap()).collect();
    let mut gpu = GrainWorld::new(context(), settings, solids).unwrap();
    let gpu_ids = gpu.create_grains(grains).unwrap();
    if let Some(load) = load {
        gpu.set_load(gpu_ids[0], load).unwrap();
        cpu.set_grain_targets(&[GrainTarget {
            grain: ids[0],
            position: load.target,
            local_anchor: load.local_anchor,
            stiffness: load.stiffness,
            damping: load.damping,
        }])
        .unwrap();
    }
    gpu.advance(steps).unwrap();
    for _ in 0..steps {
        cpu.step().unwrap();
        assert_eq!(cpu.last_step_report().attempts, 1, "{name} should not need halving");
    }
    let snapshot = ready(&mut gpu);
    assert_eq!(snapshot.completed_steps, steps);
    let mut worst = 0.0f32;
    for (id, (_, actual)) in ids.iter().zip(&snapshot.grains) {
        let expected = cpu.grain(*id).unwrap();
        let turn = 1.0 - actual.rotation.dot(expected.rotation).abs();
        worst = worst
            .max((actual.position - expected.position).length())
            .max(0.1 * (actual.velocity - expected.velocity).length())
            .max(0.01 * (actual.angular_velocity - expected.angular_velocity).length())
            .max(turn);
    }
    assert!(worst <= tolerance, "{name}: off by {worst}");
    let statistics = cpu.grain_statistics();
    assert_eq!(snapshot.contact_count, statistics.contacts, "{name}");
    let pairs = snapshot.contacts.iter().filter(|c| match c.partner {
        GrainPartner::Grain(other) => c.grain < other,
        GrainPartner::Solid(_) => true,
    });
    assert_eq!(pairs.count() as u32, statistics.contacts, "{name}");
    if load.is_none() {
        let difference = (snapshot.elastic_energy - statistics.elastic_energy).abs();
        assert!(difference <= 1.0e-5 + 0.01 * statistics.elastic_energy, "{name}: {difference}");
    }
}

#[test]
fn small_scenes_match_the_cpu_world() {
    let pair = [
        GrainDesc {
            velocity: v(0.5, 0.0, 0.0),
            angular_velocity: v(0.0, 0.0, 10.0),
            ..grain(v(0.0, 0.0, 1.0), 0.06)
        },
        GrainDesc {
            velocity: v(-0.3, 0.0, 0.0),
            angular_velocity: v(5.0, 0.0, -4.0),
            ..grain(v(0.145, 0.03, 1.0), 0.08)
        },
    ];
    compare("pair", &[], &pair, None, 480, 2.0e-5);
    let load = GrainLoad {
        target: v(0.1, 0.05, 1.1),
        local_anchor: v(0.0, 0.03, 0.0),
        stiffness: 60.0,
        damping: 4.0,
        ..GrainLoad::default()
    };
    compare("target", &[], &pair[..1], Some(load), 1600, 2.0e-5);
    let solids = [
        floor(),
        GrainSolid {
            size: v(0.5, 0.5, 0.3),
            position: v(0.0, 0.0, 0.22),
            rotation: Quat::from_xyzw(0.1, 0.0, 0.0, 1.0).normalize(),
            angular_velocity: v(0.0, 0.0, 0.5),
            friction: 0.8,
            ..GrainSolid::default()
        },
        GrainSolid {
            shape: Shape::Sphere,
            size: Vec3::splat(0.4),
            position: v(0.8, 0.0, 0.2),
            velocity: v(0.05, 0.0, 0.02),
            ..GrainSolid::default()
        },
    ];
    let rolling = |position, velocity, spin| GrainDesc {
        velocity,
        angular_velocity: v(0.0, spin, 0.0),
        ..grain(position, 0.06)
    };
    let grains = [
        rolling(v(0.05, 0.0, 0.45), v(0.2, 0.0, 0.0), 0.0),
        rolling(v(0.26, 0.1, 0.45), Vec3::ZERO, 0.0),
        rolling(v(0.82, 0.03, 0.5), Vec3::ZERO, 0.0),
        rolling(v(-0.8, 0.0, 0.06), v(0.8, 0.2, 0.0), -6.0),
    ];
    compare("shapes", &solids, &grains, None, 2400, 1.0e-4);
}

#[test]
fn a_settling_pile_matches_the_cpu_world() {
    // Collisions amplify rounding, so the comparison ends before that shows.
    let grains = pile([5, 5, 5], v(-0.25, -0.25, 0.058));
    compare("pile", &[floor()], &grains, None, 480, 3.0e-4);
}

#[test]
fn an_elastic_collision_follows_the_half_period_and_restores_speed() {
    let mut world = GrainWorld::new(context(), floating(2), &[]).unwrap();
    let mut descs = [grain(v(-0.0601, 0.0, 0.0), 0.06), grain(v(0.0601, 0.0, 0.0), 0.06)];
    for (desc, speed) in descs.iter_mut().zip([0.4, -0.4]) {
        desc.material = ELASTIC;
        desc.velocity.x = speed;
    }
    let mass = descs[0].state().unwrap().mass;
    world.create_grains(&descs).unwrap();
    // Half a period of the pair, m/2 on a spring of k.
    let dt = settings(2).dt;
    let contact_time = std::f32::consts::PI * (0.5 * mass / ELASTIC.normal_stiffness).sqrt();
    let mut touching = 0;
    let mut deepest = 0.0f32;
    for _ in 0..200 {
        world.advance(1).unwrap();
        let snapshot = ready(&mut world);
        touching += snapshot.contact_count;
        deepest = deepest.max(snapshot.maximum_overlap * 0.06);
    }
    let duration = touching as f32 * dt;
    assert!((duration - contact_time).abs() <= 1.5 * dt, "{duration} is not {contact_time}");
    let expected = 0.8 * (0.5 * mass / ELASTIC.normal_stiffness).sqrt();
    assert!((deepest - expected).abs() < 0.05 * expected, "{deepest} is not {expected}");
    let grains = ready(&mut world).grains;
    assert!((grains[0].1.velocity.x + 0.4).abs() < 0.02, "{:?}", grains[0].1.velocity);
    assert!((grains[1].1.velocity.x - 0.4).abs() < 0.02);
}

#[test]
fn contacts_conserve_momentum_and_lose_energy() {
    let settings = GrainSettings { dt: 1.0 / 16000.0, ..floating(512) };
    let mut world = GrainWorld::new(context(), settings, &[]).unwrap();
    let mut descs = pile([8, 8, 8], Vec3::splat(-0.4));
    for (index, desc) in descs.iter_mut().enumerate() {
        // Implodes, with uneven shear and spin.
        let phase = index as f32;
        desc.velocity = -desc.position + v(phase.sin(), phase.cos(), (2.0 * phase).sin()) * 0.2;
        desc.angular_velocity = v((3.0 * phase).cos(), phase.sin(), 1.0) * 5.0;
    }
    world.create_grains(&descs).unwrap();
    let totals = |snapshot: &GrainSnapshot| {
        let mut linear = [0.0f64; 3];
        let mut angular = [0.0f64; 3];
        let mut energy = f64::from(snapshot.elastic_energy);
        for (_, g) in &snapshot.grains {
            let momentum = g.velocity.as_dvec3() * f64::from(g.mass);
            let spin = g.angular_velocity.as_dvec3() * f64::from(g.inertia);
            let moment = g.position.as_dvec3().cross(momentum) + spin;
            for axis in 0..3 {
                linear[axis] += momentum[axis];
                angular[axis] += moment[axis];
            }
            energy += 0.5 * momentum.dot(g.velocity.as_dvec3());
            energy += 0.5 * spin.dot(g.angular_velocity.as_dvec3());
        }
        (linear, angular, energy)
    };
    let mut before = totals(&ready(&mut world));
    for _ in 0..5 {
        world.advance(250).unwrap();
        let snapshot = ready(&mut world);
        assert!(snapshot.contact_count > 100);
        let after = totals(&snapshot);
        for axis in 0..3 {
            assert!((after.0[axis] - before.0[axis]).abs() < 2.0e-5, "{before:?} {after:?}");
            assert!((after.1[axis] - before.1[axis]).abs() < 1.0e-4, "{before:?} {after:?}");
        }
        assert!(after.2 < before.2, "{} rose to {}", before.2, after.2);
        before = after;
    }
}

#[test]
fn a_sliding_grain_starts_to_roll_at_five_sevenths_of_its_speed() {
    let settings = settings(1);
    let mut world = GrainWorld::new(context(), settings, &[floor()]).unwrap();
    let friction = (STIFF.friction * floor().friction).sqrt();
    let start = GrainDesc { velocity: v(1.0, 0.0, 0.0), ..grain(v(0.0, 0.0, 0.0595), 0.06) };
    world.create_grain(&start).unwrap();
    // Sliding ends after 2 v / (7 mu g).
    world.advance((0.02 / settings.dt) as u32).unwrap();
    let sliding = ready(&mut world).grains[0].1;
    let expected = 1.0 - friction * 9.81 * 0.02;
    assert!((sliding.velocity.x - expected).abs() < 0.02, "{} {expected}", sliding.velocity.x);
    world.advance((0.6 / settings.dt) as u32).unwrap();
    let rolling = ready(&mut world).grains[0].1;
    assert!((rolling.velocity.x - 5.0 / 7.0).abs() < 0.01, "{}", rolling.velocity.x);
    assert!((rolling.angular_velocity.y * 0.06 - rolling.velocity.x).abs() < 0.01);
}

#[test]
fn shear_history_holds_a_grain_on_a_slope_only_below_the_friction_angle() {
    // Gravity tilts instead of the floor, and a torque cancels the moment that
    // would roll the grain.
    let friction = (STIFF.friction * floor().friction).sqrt();
    for (slope, holds) in [(0.8 * friction, true), (1.2 * friction, false)] {
        let mut settings = settings(1);
        settings.gravity = [9.81 * slope, 0.0, -9.81];
        let mut world = GrainWorld::new(context(), settings, &[floor()]).unwrap();
        let material = GrainMaterial { normal_damping: 60.0, tangent_damping: 60.0, ..STIFF };
        let desc = GrainDesc { material, ..grain(v(0.0, 0.0, 0.06), 0.06) };
        let mass = desc.state().unwrap().mass;
        let id = world.create_grain(&desc).unwrap();
        let drag = mass * 9.81 * slope.min(friction);
        let load = GrainLoad { torque: v(0.0, -drag * 0.06, 0.0), ..GrainLoad::default() };
        world.set_load(id, load).unwrap();
        world.advance(3840).unwrap();
        let snapshot = ready(&mut world);
        let moved = snapshot.grains[0].1.position.x;
        assert_eq!(moved.abs() < 2.0e-3, holds, "slope {slope} moved {moved}");
        assert_eq!(snapshot.contacts.len(), 1);
        let contact = snapshot.contacts[0];
        assert_eq!((contact.partner, snapshot.retained_histories), (GrainPartner::Solid(0), 1));
        let force = -contact.impulse.x * 7680.0;
        assert!((force - drag).abs() < 0.02 * drag, "{force} against {drag}");
        if holds {
            // At rest, the spring alone carries the load.
            let shear = -contact.displacement.x * STIFF.tangent_stiffness;
            assert!((shear.abs() - drag).abs() < 0.02 * drag, "{shear} against {drag}");
        }
    }
}

#[test]
fn a_floor_carries_the_weight_of_a_settled_pile() {
    let mut settings = settings(64);
    settings.damping = 2.0;
    let solids = [
        floor(),
        GrainSolid { filter: CollisionFilter { mask: 0, ..Default::default() }, ..floor() },
    ];
    let mut world = GrainWorld::new(context(), settings, &solids).unwrap();
    let descs = pile([4, 4, 4], v(-0.2, -0.2, 0.058));
    let weight: f32 = descs.iter().map(|desc| desc.state().unwrap().mass * 9.81).sum();
    world.create_grains(&descs).unwrap();
    world.advance(20000).unwrap();
    let before = ready(&mut world).reactions;
    world.advance(7680).unwrap();
    let snapshot = ready(&mut world);
    let push = snapshot.reactions[0].impulse - before[0].impulse;
    assert!((push.z + weight).abs() < 0.03 * weight, "{push} for {weight}");
    assert_eq!(snapshot.reactions[1].impulse, Vec3::ZERO);
    // The moment about the center of the floor matches the center of mass.
    let mass: f32 = snapshot.grains.iter().map(|(_, g)| g.mass).sum();
    let center = snapshot.grains.iter().map(|(_, g)| g.position * g.mass).sum::<Vec3>() / mass;
    let moment = snapshot.reactions[0].angular_impulse - before[0].angular_impulse;
    let expected = (center - floor().position).cross(v(0.0, 0.0, -weight));
    assert!((moment - expected).length() < 0.05 * weight * 0.5, "{moment} {expected}");
}

#[test]
fn an_unstable_step_is_rejected_whole_and_can_resume_with_smaller_steps() {
    // Four times the stable stiffness, plus a bystander.
    let stiff = GrainMaterial { normal_stiffness: 1.0e6, ..ELASTIC };
    let near = GrainDesc { material: stiff, ..grain(v(0.119, 0.0, 0.0), 0.06) };
    let descs = [
        GrainDesc { material: stiff, ..grain(Vec3::ZERO, 0.06) },
        near,
        GrainDesc { velocity: v(1.0, 0.0, 0.0), ..grain(v(0.0, 2.0, 0.0), 0.06) },
    ];
    let mut world = GrainWorld::new(context(), floating(3), &[]).unwrap();
    world.create_grains(&descs).unwrap();
    let before = world.snapshot(true).unwrap();
    world.advance(3).unwrap();
    let rejected = world.snapshot(true).unwrap();
    assert_eq!((rejected.status, rejected.completed_steps), (WorldStatus::Rejected, 0));
    assert_eq!(rejected.failure, Some(StepFailure::GrainStability));
    assert_eq!(rejected.grains, before.grains);
    world.resume();
    let report = world.step(1).unwrap();
    assert_eq!(report.attempts, 2);
    assert_eq!(world.snapshot(false).unwrap().status, WorldStatus::Rejected);
    world.resume();
    let report = world.step(8).unwrap();
    assert!(report.subdivision_level >= 2, "{report:?}");
    let after = ready(&mut world);
    // The whole interval passed once.
    let dt = floating(3).dt;
    assert!((after.grains[2].1.position.x - dt).abs() < 1.0e-6);
    assert!(after.grains[0].1.velocity.x < -0.01);

    // A step that would create a deep overlap is refused as well.
    let mut world = GrainWorld::new(context(), floating(2), &[]).unwrap();
    let fast = GrainDesc { velocity: v(100.0, 0.0, 0.0), ..grain(v(-0.2, 0.0, 0.0), 0.06) };
    world.create_grains(&[fast, grain(Vec3::ZERO, 0.06)]).unwrap();
    world.advance(1).unwrap();
    assert_eq!(world.snapshot(false).unwrap().status, WorldStatus::Rejected);
}

#[test]
fn every_overlap_of_a_dense_cloud_is_found_once_per_grain() {
    // Mixed radii at many cells, some negative, against brute force.
    let mut seed = 7u32;
    let mut random = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1 << 24) as f32
    };
    let mut descs: Vec<GrainDesc> = Vec::new();
    while descs.len() < 2000 {
        let position = v(random(), random(), random()) * 1.5 - 1.7;
        let radius = 0.03 + 0.05 * random() * random();
        // Limited overlap, as the solver refuses deep ones.
        if descs.iter().all(|other| {
            let reach = radius + other.radius - 0.1 * radius.min(other.radius);
            (position - other.position).length() > reach
        }) {
            descs.push(GrainDesc { radius, ..grain(position, radius) });
        }
        if descs.len() % 5 == 1 {
            descs.last_mut().unwrap().filter.group = -3;
        }
    }
    let mut settings = floating(4096);
    settings.dt = 1.0e-5;
    let mut world = GrainWorld::new(context(), settings, &[]).unwrap();
    let ids = world.create_grains(&descs).unwrap();
    let slots: HashMap<_, _> = ids.iter().zip(0usize..).collect();
    let mut expected = Vec::new();
    for (i, a) in descs.iter().enumerate() {
        for (j, b) in descs.iter().enumerate() {
            let touch = (a.position - b.position).length() < a.radius + b.radius;
            if i != j && touch && a.filter.allows(b.filter) {
                expected.push((i, j));
            }
        }
    }
    assert!(expected.len() > 300, "{}", expected.len());
    world.advance(1).unwrap();
    let snapshot = ready(&mut world);
    let mut found: Vec<_> = snapshot
        .contacts
        .iter()
        .map(|contact| match contact.partner {
            GrainPartner::Grain(other) => (slots[&contact.grain], slots[&other]),
            GrainPartner::Solid(_) => unreachable!(),
        })
        .collect();
    found.sort_unstable();
    assert_eq!(found, expected);
    assert_eq!(snapshot.contact_count as usize * 2, expected.len());
    // Both sides of a contact report exactly opposite impulses.
    let impulses: HashMap<_, _> = found.iter().zip(0..).collect();
    let sorted: HashMap<_, _> = snapshot
        .contacts
        .iter()
        .map(|c| match c.partner {
            GrainPartner::Grain(other) => ((c.grain, other), c.impulse),
            GrainPartner::Solid(_) => unreachable!(),
        })
        .collect();
    assert_eq!(impulses.len(), sorted.len());
    for ((a, b), impulse) in &sorted {
        assert_eq!(*impulse, -sorted[&(*b, *a)]);
    }
    // Every contact continues in the next step.
    world.advance(1).unwrap();
    assert_eq!(ready(&mut world).retained_histories as usize, expected.len());
}

#[test]
fn grains_come_and_go_without_leaking_history() {
    let mut settings = settings(3);
    settings.damping = 5.0;
    let mut world = GrainWorld::new(context(), settings, &[floor()]).unwrap();
    let place = |x: f32| grain(v(x, 0.0, 0.0595), 0.06);
    let a = world.create_grain(&place(0.0)).unwrap();
    let b = world.create_grain(&place(1.0)).unwrap();
    world.create_grain(&place(2.0)).unwrap();
    assert!(world.create_grain(&place(3.0)).is_err());
    world.advance(10).unwrap();
    assert_eq!(ready(&mut world).retained_histories, 3);
    world.remove_grain(b).unwrap();
    assert!(!world.contains(b) && world.contains(a));
    assert!(world.remove_grain(b).is_err() && world.set_load(b, GrainLoad::default()).is_err());
    let c = world.create_grain(&place(1.0)).unwrap();
    assert_ne!(b, c);
    world.advance(1).unwrap();
    let snapshot = ready(&mut world);
    // The new grain in the old slot begins a fresh contact.
    assert_eq!((snapshot.contact_count, snapshot.retained_histories), (3, 2));
    assert_eq!(snapshot.grains.iter().map(|(id, _)| *id).collect::<Vec<_>>(), world.grains());
}

#[test]
fn the_largest_world_runs_within_default_device_limits() {
    let mut settings = settings(131_072);
    settings.limits.contacts = 262_144;
    let mut world = GrainWorld::new(context(), settings, &[floor()]).unwrap();
    // Columns of three, each on the floor and in contact.
    let descs: Vec<_> = (0..131_072u32)
        .map(|i| {
            let [x, y, z] = [i % 209, i / 209 % 209, i / (209 * 209)].map(|i| i as f32);
            grain(v((x - 104.0) * 0.035, (y - 104.0) * 0.035, 0.0149 + z * 0.0298), 0.015)
        })
        .map(|desc| GrainDesc { density: 50_000.0, ..desc })
        .collect();
    world.create_grains(&descs).unwrap();
    world.advance(4).unwrap();
    let snapshot = ready(&mut world);
    let expected = descs.len() as u32;
    assert_eq!((snapshot.contact_count, snapshot.completed_steps), (expected, 4));
}

#[test]
fn invalid_grain_worlds_are_refused() {
    let new = |settings, solids: &[GrainSolid]| GrainWorld::new(context(), settings, solids);
    assert!(new(GrainSettings { dt: 0.0, ..settings(4) }, &[]).is_err());
    assert!(new(GrainSettings { damping: f32::NAN, ..settings(4) }, &[]).is_err());
    let flat = GrainSolid { size: v(1.0, 0.0, 1.0), ..GrainSolid::default() };
    assert!(new(settings(4), &[flat]).is_err());
    let mut few = settings(4);
    few.limits.boundary_visits = 7;
    assert!(new(few, &[floor(); 2]).is_err());
    let mut world = new(settings(4), &[floor()]).unwrap();
    let lost = GrainDesc { position: v(f32::NAN, 0.0, 0.0), ..GrainDesc::default() };
    assert!(world.create_grains(&[GrainDesc::default(), lost]).is_err());
    assert!(world.grains().is_empty());
    // An empty world still counts its steps.
    world.advance(2).unwrap();
    assert_eq!(ready(&mut world).completed_steps, 2);
}
