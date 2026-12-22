//! The coupled CPU world against the archived C++ world.
//! `tests/reference/engine.cpp` builds the same scenes.

use fidgets_physics::cpu::{
    BodyDesc, BodyId, CollisionFilter, GrainDesc, GrainMaterial, GrainTarget, ImpulseCommand,
    JointDesc, KinematicCommand, MeshNodeTarget, Motion, MpmGrid, MpmMaterial, MpmPoint, MpmTarget,
    PhysicsWorld, PointSpace, Quat, Shape, SoftBodyDesc, SoftCollision, SoftNodeDesc, SpringDesc,
    Vec3, WorldConfig,
};

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

fn state(world: &PhysicsWorld) -> Vec<f32> {
    let mut out = Vec::new();
    let mut solid = |position: Vec3, velocity: Vec3, spin: Vec3, rotation: Quat| {
        for vector in [position, velocity, spin] {
            out.extend(vector.to_array());
        }
        out.extend(rotation.to_array());
    };
    for body in world.bodies().into_iter().filter_map(|id| world.body(id)) {
        solid(body.position, body.velocity, body.angular_velocity, body.rotation);
    }
    for grain in world.grains().into_iter().filter_map(|id| world.grain(id)) {
        solid(grain.position, grain.velocity, grain.angular_velocity, grain.rotation);
    }
    for mesh in world.meshes().into_iter().filter_map(|id| world.mesh(id)) {
        for node in mesh.nodes() {
            out.extend(node.position.to_array());
            out.extend(node.velocity.to_array());
        }
    }
    for material in world.mpm_bodies().into_iter().filter_map(|id| world.mpm(id)) {
        for point in material.points() {
            out.extend(point.position.to_array());
            out.extend(point.velocity.to_array());
            out.push(point.volume_ratio);
        }
    }
    out
}

fn counts(world: &PhysicsWorld) -> Vec<f32> {
    let report = world.last_step_report();
    let grains = world.grain_statistics();
    let surface = world.collision_statistics();
    let active = world.surface_contacts().iter().filter(|contact| contact.active).count();
    [
        report.committed_substeps as usize,
        report.attempts as usize,
        grains.contacts as usize,
        grains.retained_histories as usize,
        active,
        surface.warm_started_contacts,
        surface.swept_contacts,
        world.mpm_contacts().len(),
    ]
    .map(|count| count as f32)
    .to_vec()
}

/// Run a scene and compare it with everything the archived world printed.
fn check(name: &str, tolerance: f32, build: impl FnOnce(&mut PhysicsWorld)) {
    let numbers = |text: &str| -> Vec<f32> {
        text.split_whitespace().filter_map(|word| word.parse().ok()).collect()
    };
    let header = format!("scene {name} ");
    let mut lines = include_str!("reference/engine.txt")
        .lines()
        .skip_while(|line| !line.starts_with(&header))
        .take_while(|line| !line.starts_with("scene") || line.starts_with(&header));
    let rate: f64 = lines.next().unwrap()[header.len()..].parse().unwrap();
    let config = WorldConfig { timestep: rate.recip(), ..WorldConfig::default() };
    let mut world = PhysicsWorld::new(config).unwrap();
    build(&mut world);
    let mut checks = 0;
    for line in lines {
        let (kind, rest) = line.split_once(' ').unwrap();
        let expected = numbers(rest);
        if kind == "counts" {
            assert_eq!(counts(&world), expected, "{name} step {}", world.step_count());
            continue;
        }
        while (world.step_count() as f32) < expected[0] {
            world.step().unwrap_or_else(|error| panic!("{name}: {error} {}", world.step_count()));
        }
        if kind == "rejected" {
            assert!(world.step().is_err(), "{name}: {line}");
            assert_eq!(world.last_step_report().attempts as f32, expected[1], "{name}");
            continue;
        }
        let actual = state(&world);
        assert_eq!(actual.len(), expected.len() - 1, "{name}");
        let differences = actual.iter().zip(&expected[1..]).map(|(a, b)| (a - b).abs());
        let worst = differences.fold(0.0f32, |worst, difference| {
            if difference.is_nan() {
                f32::INFINITY
            } else {
                worst.max(difference)
            }
        });
        assert!(worst <= tolerance, "{name} step {}: off by {worst}", world.step_count());
        checks += 1;
    }
    assert!(checks > 0);
}

fn floor(world: &mut PhysicsWorld) -> BodyId {
    let desc = BodyDesc {
        motion: Motion::Fixed,
        size: v(8.0, 8.0, 1.0),
        position: v(0.0, 0.0, -0.5),
        ..BodyDesc::default()
    };
    world.create_body(&desc).unwrap()
}

fn solid(shape: Shape, size: Vec3, position: Vec3, density: f32) -> BodyDesc {
    BodyDesc { shape, size, position, density, ..BodyDesc::default() }
}

fn cube(size: Vec3, position: Vec3, density: f32) -> BodyDesc {
    solid(Shape::Box, size, position, density)
}

fn ball(diameter: f32, position: Vec3, density: f32) -> BodyDesc {
    solid(Shape::Sphere, Vec3::splat(diameter), position, density)
}

fn stiff_grain(position: Vec3, radius: f32) -> GrainDesc {
    let material = GrainMaterial {
        normal_stiffness: 20000.0,
        tangent_stiffness: 8000.0,
        normal_damping: 15.0,
        tangent_damping: 8.0,
        friction: 0.5,
    };
    GrainDesc { position, radius, material, ..GrainDesc::default() }
}

fn pile(world: &mut PhysicsWorld, [nx, ny, nz]: [u32; 3], base: Vec3) {
    for index in 0..nx * ny * nz {
        let [x, y, z] = [index % nx, index / nx % ny, index / (nx * ny)];
        let radius = 0.05 + 0.005 * ((x + 2 * y + z) % 3) as f32;
        let [x, y, z] = [x, y, z].map(|i| i as f32);
        let offset = v(x * 0.115 + z * 0.02, y * 0.115 - z * 0.015, z * 0.112);
        world.create_grain(&stiff_grain(base + offset, radius)).unwrap();
    }
}

fn mat(n: u32, spacing: f32, base: Vec3, pinned: bool) -> SoftBodyDesc {
    let mut desc =
        SoftBodyDesc { collision: SoftCollision::FrictionalShapes, ..SoftBodyDesc::default() };
    for index in 0..n * n {
        let [x, y] = [index % n, index / n];
        let edge = x == 0 || y == 0 || x == n - 1 || y == n - 1;
        let position = base + v(x as f32 * spacing, y as f32 * spacing, 0.0);
        desc.nodes.push(SoftNodeDesc::new(position, if pinned && edge { 0.0 } else { 2.0 }));
        let [right, up] = [x + 1 < n, y + 1 < n];
        if right {
            desc.edges.push([index, index + 1]);
        }
        if up {
            desc.edges.push([index, index + n]);
        }
        if right && up {
            desc.edges.push([index, index + n + 1]);
            desc.surface.push([index, index + 1, index + n + 1]);
            desc.surface.push([index, index + n + 1, index + n]);
        }
    }
    desc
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

#[test]
fn rigid_scenes_match_the_archived_world() {
    check("rigid_stack", 2.0e-5, |w| {
        floor(w);
        for i in 0..4 {
            let i = i as f32;
            let position = v(0.05 * i, -0.03 * i, 0.21 + 0.41 * i);
            w.create_body(&cube(v(0.6, 0.5, 0.4), position, 1.0)).unwrap();
        }
        w.create_body(&BodyDesc {
            velocity: v(4.0, 0.0, 0.0),
            angular_velocity: v(0.0, 8.0, 0.0),
            ..ball(0.5, v(-2.0, 0.1, 0.26), 3.0)
        })
        .unwrap();
        w.create_body(&BodyDesc {
            velocity: v(-1.0, 0.0, 0.0),
            angular_velocity: v(2.0, 3.0, 1.0),
            rotation: Quat::from_xyzw(0.2, 0.3, 0.1, 0.9),
            ..cube(v(0.3, 0.3, 0.9), v(1.5, 0.0, 1.0), 2.0)
        })
        .unwrap();
    });
    check("rigid_joints", 2.0e-5, |w| {
        let base = floor(w);
        let bar = v(0.4, 0.2, 0.2);
        let a = w.create_body(&cube(bar, v(0.0, 0.0, 2.0), 2.0)).unwrap();
        let spin = v(0.0, 0.0, 1.0);
        let b = BodyDesc { angular_velocity: spin, ..cube(bar, v(0.45, 0.0, 2.0), 2.0) };
        let b = w.create_body(&b).unwrap();
        let c = cube(v(0.5, 0.5, 0.2), v(2.0, 0.0, 0.8), 4.0);
        let c = w.create_body(&BodyDesc { velocity: v(0.4, 0.0, 0.0), ..c }).unwrap();
        let d = w.create_body(&ball(0.4, v(-2.0, 0.0, 1.0), 1.0)).unwrap();
        let e = ball(0.4, v(-2.7, 0.0, 1.0), 1.0);
        let e = w.create_body(&BodyDesc { angular_velocity: v(0.0, 0.0, 5.0), ..e }).unwrap();
        let mut joint = |desc| w.create_joint(&desc).unwrap();
        joint(JointDesc::new(None, a, v(-0.2, 0.0, 2.0), v(-0.2, 0.0, 0.0)));
        joint(JointDesc {
            angular_stiffness: f32::INFINITY,
            ..JointDesc::new(Some(a), b, v(0.225, 0.0, 0.0), v(-0.225, 0.0, 0.0))
        });
        let coil = SpringDesc {
            a: Some(base),
            b: c,
            anchor_a: v(2.0, 0.0, 0.5),
            anchor_b: v(0.0, 0.0, -0.1),
            stiffness: 60.0,
            rest_length: Some(0.8),
        };
        w.create_mounted_spring(&coil, 20.0, 0.4).unwrap();
        w.create_gear(d, e, 1.5).unwrap();
        let mut joint = |desc| w.create_joint(&desc).unwrap();
        joint(JointDesc::new(None, d, v(-2.0, 0.0, 1.0), Vec3::ZERO));
        joint(JointDesc {
            linear_stiffness: 400.0,
            ..JointDesc::new(None, e, v(-2.7, 0.0, 1.0), Vec3::ZERO)
        });
        w.create_spring(&SpringDesc {
            a: None,
            b,
            anchor_a: v(1.0, 1.0, 3.0),
            anchor_b: v(0.2, 0.0, 0.0),
            stiffness: 5.0,
            rest_length: None,
        })
        .unwrap();
        let f = w.create_body(&cube(Vec3::splat(0.4), v(0.0, 2.0, 0.5), 1.0)).unwrap();
        let g = w.create_body(&cube(Vec3::splat(0.4), v(0.2, 2.0, 0.6), 1.0)).unwrap();
        let ignore = JointDesc::new(Some(f), g, Vec3::ZERO, Vec3::ZERO);
        w.create_joint(&JointDesc { linear_stiffness: 0.0, ..ignore }).unwrap();
    });
    check("commands", 2.0e-5, |w| {
        floor(w);
        let body = w.create_body(&cube(Vec3::splat(0.4), v(0.0, 0.0, 0.2), 2.0)).unwrap();
        let pusher = cube(Vec3::splat(0.4), v(-1.2, 0.0, 0.25), 0.0);
        let pusher = w.create_body(&BodyDesc { motion: Motion::Kinematic, ..pusher }).unwrap();
        w.enqueue_velocity(KinematicCommand {
            body: pusher,
            velocity: v(2.0, 0.0, 0.0),
            angular_velocity: v(0.0, 0.0, 1.0),
            step: 3,
        })
        .unwrap();
        for (impulse, point, step, space) in [
            (v(0.3, 0.1, 0.2), v(0.1, 0.1, 0.3), 5, PointSpace::World),
            (v(0.0, 0.1, 0.0), v(0.2, 0.0, 0.0), 9, PointSpace::Local),
        ] {
            w.enqueue_impulse(ImpulseCommand { body, impulse, point, step, space }).unwrap();
        }
        let top = cube(v(0.3, 0.2, 0.1), v(2.0, 0.0, 2.0), 2.0);
        w.create_body(&BodyDesc { angular_velocity: v(90.0, 30.0, 0.0), ..top }).unwrap();
    });
}

#[test]
fn grain_scenes_match_the_archived_world() {
    check("grain_pair", 2.0e-5, |w| {
        w.create_grain(&GrainDesc {
            velocity: v(0.5, 0.0, 0.0),
            angular_velocity: v(0.0, 0.0, 10.0),
            ..stiff_grain(v(0.0, 0.0, 1.0), 0.06)
        })
        .unwrap();
        w.create_grain(&GrainDesc {
            velocity: v(-0.3, 0.0, 0.0),
            angular_velocity: v(5.0, 0.0, -4.0),
            ..stiff_grain(v(0.145, 0.03, 1.0), 0.08)
        })
        .unwrap();
    });
    check("grain_shapes", 1.0e-4, |w| {
        floor(w);
        let plate = cube(v(0.5, 0.5, 0.3), v(0.0, 0.0, 0.22), 300.0);
        let rotation = Quat::from_xyzw(0.1, 0.0, 0.0, 1.0);
        w.create_body(&BodyDesc { rotation, ..plate }).unwrap();
        w.create_body(&ball(0.4, v(0.8, 0.0, 0.2), 300.0)).unwrap();
        for (position, velocity, spin) in [
            (v(0.05, 0.0, 0.45), v(0.2, 0.0, 0.0), 0.0),
            (v(0.26, 0.1, 0.45), Vec3::ZERO, 0.0),
            (v(0.82, 0.03, 0.5), Vec3::ZERO, 0.0),
            (v(-0.8, 0.0, 0.06), v(0.8, 0.2, 0.0), -6.0),
        ] {
            let grain = stiff_grain(position, 0.06);
            let angular_velocity = v(0.0, spin, 0.0);
            w.create_grain(&GrainDesc { velocity, angular_velocity, ..grain }).unwrap();
        }
    });
    check("grain_pile", 1.0e-4, |w| {
        floor(w);
        pile(w, [4, 4, 4], v(-0.2, -0.2, 0.058));
        // Falls through everything.
        w.create_grain(&GrainDesc {
            position: v(0.0, 0.0, 1.0),
            filter: CollisionFilter { mask: 0, ..CollisionFilter::default() },
            ..GrainDesc::default()
        })
        .unwrap();
    });
    check("grain_target", 2.0e-5, |w| {
        let position = v(0.0, 0.0, 1.0);
        let grain = w.create_grain(&GrainDesc { position, ..GrainDesc::default() }).unwrap();
        w.set_grain_targets(&[GrainTarget {
            grain,
            position: v(0.1, 0.05, 1.1),
            local_anchor: v(0.0, 0.03, 0.0),
            stiffness: 60.0,
            damping: 4.0,
        }])
        .unwrap();
    });
    check("grain_refused", 2.0e-5, |w| {
        floor(w);
        w.create_body(&BodyDesc {
            velocity: v(1.0, 0.0, 0.0),
            angular_velocity: v(0.0, 1.0, 0.0),
            ..cube(Vec3::splat(0.4), v(1.0, 0.0, 0.3), 2.0)
        })
        .unwrap();
        let position = v(0.0, 0.0, 0.4);
        w.create_grain(&GrainDesc { position, ..GrainDesc::default() }).unwrap();
    });
}

#[test]
fn material_scenes_match_the_archived_world() {
    check("mpm_fall", 2.0e-5, |w| {
        floor(w);
        let points = block([5, 5, 4], v(-0.2, -0.2, 0.15), v(0.2, 0.0, -0.5));
        w.create_mpm(GRID, points).unwrap();
    });
    check("mpm_solids", 2.0e-5, |w| {
        floor(w);
        let plate = cube(v(0.5, 0.5, 0.3), v(0.0, 0.0, 0.8), 400.0);
        w.create_body(&BodyDesc { angular_velocity: v(0.0, 0.0, 1.0), ..plate }).unwrap();
        w.create_grain(&GrainDesc {
            position: v(0.5, 0.1, 0.8),
            radius: 0.2,
            ..GrainDesc::default()
        })
        .unwrap();
        let points = block([6, 5, 4], v(-0.2, -0.2, 0.15), Vec3::ZERO);
        let material = w.create_mpm(GRID, points).unwrap();
        w.set_mpm_targets(&[
            MpmTarget::new(material, 0, v(-0.4, -0.4, 0.3)),
            MpmTarget {
                material,
                point: 7,
                position: v(-0.3, -0.3, 0.4),
                frequency: 20.0,
                max_acceleration: 90.0,
            },
        ])
        .unwrap();
    });
}

#[test]
fn soft_scenes_match_the_archived_world() {
    check("soft_contacts", 5.0e-5, |w| {
        let mesh = w.create_mesh(mat(6, 0.3, v(-0.75, -0.75, 1.0), true)).unwrap();
        w.create_body(&BodyDesc {
            velocity: v(0.3, 0.0, -1.0),
            angular_velocity: v(0.0, 2.0, 0.0),
            ..ball(0.4, v(0.03, 0.05, 1.25), 30.0)
        })
        .unwrap();
        w.create_body(&BodyDesc {
            angular_velocity: v(0.0, 0.0, 1.0),
            rotation: Quat::from_xyzw(0.1, 0.05, 0.0, 1.0),
            ..cube(v(0.3, 0.3, 0.2), v(-0.4, 0.3, 1.12), 30.0)
        })
        .unwrap();
        w.create_body(&BodyDesc {
            motion: Motion::Kinematic,
            velocity: v(0.0, 0.0, 0.5),
            angular_velocity: v(0.0, 3.0, 0.0),
            ..ball(0.3, v(0.4, -0.4, 0.7), 1.0)
        })
        .unwrap();
        let position = v(-0.1, 0.1, 1.1);
        w.set_node_targets(&[MeshNodeTarget { mesh, node: 14, position, stiffness: 40.0 }])
            .unwrap();
    });
    check("soft_sweep", 5.0e-5, |w| {
        w.create_mesh(mat(6, 0.3, v(-0.75, -0.75, 1.0), true)).unwrap();
        let bullet = ball(0.2, v(0.03, 0.05, 1.4), 100.0);
        w.create_body(&BodyDesc { velocity: v(0.0, 0.0, -30.0), ..bullet }).unwrap();
    });
    check("soft_attached", 5.0e-5, |w| {
        floor(w);
        let mut cloth = mat(4, 0.3, v(-0.45, -0.45, 1.5), false);
        cloth.collision = SoftCollision::Disabled;
        let mesh = w.create_mesh(cloth).unwrap();
        let weight = cube(Vec3::splat(0.3), v(-0.45, -0.45, 1.3), 20.0);
        let weight = w.create_body(&weight).unwrap();
        let hand = BodyDesc {
            motion: Motion::Kinematic,
            velocity: v(0.3, 0.0, 0.2),
            ..cube(Vec3::splat(0.2), v(0.45, 0.45, 1.6), 1.0)
        };
        let hand = w.create_body(&hand).unwrap();
        w.attach(mesh, 0, weight, v(0.0, 0.0, 0.15)).unwrap();
        w.attach(mesh, 15, hand, v(0.0, 0.0, -0.1)).unwrap();
    });
    check("soft_grains", 1.0e-4, |w| {
        let mut cloth = mat(5, 0.2, v(-0.4, -0.4, 0.5), true);
        cloth.friction = 0.8;
        w.create_mesh(cloth).unwrap();
        pile(w, [3, 3, 2], v(-0.12, -0.11, 0.57));
    });
    check("mixed", 1.0e-4, |w| {
        floor(w);
        w.create_mesh(mat(5, 0.25, v(-0.5, -0.5, 0.6), true)).unwrap();
        w.create_body(&ball(0.3, v(0.1, 0.1, 0.8), 40.0)).unwrap();
        w.create_body(&cube(Vec3::splat(0.3), v(1.2, 0.0, 0.16), 200.0)).unwrap();
        pile(w, [2, 3, 2], v(-0.3, -0.2, 0.67));
        pile(w, [2, 2, 3], v(1.13, -0.05, 0.37));
    });
}
