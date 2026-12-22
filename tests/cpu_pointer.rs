//! Picking and dragging against the archived C++ pointer.
//! `tests/reference/pointer.cpp` builds the same scenes.

use fidgets_physics::cpu::{
    BodyDesc, GrainDesc, GrainMaterial, Motion, MpmGrid, MpmMaterial, MpmPoint, PhysicsWorld,
    PointerRay, PointerSettings, PointerTarget, Quat, Shape, SoftBodyDesc, SoftNodeDesc, Vec3,
    WorldConfig, WorldPointer,
};

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

fn lines(name: &str) -> impl Iterator<Item = Vec<f32>> + '_ {
    include_str!("reference/pointer.txt")
        .lines()
        .filter_map(move |line| line.strip_prefix(name)?.strip_prefix(' '))
        .map(|line| line.split_whitespace().filter_map(|word| word.parse().ok()).collect())
}

fn solid(shape: Shape, motion: Motion, size: Vec3, position: Vec3, rotation: Quat) -> BodyDesc {
    BodyDesc { shape, motion, size, position, rotation, density: 40.0, ..Default::default() }
}

fn objects(world: &mut PhysicsWorld) {
    let q = Quat::from_array([0.1, 0.2, 0.3, 0.9]).normalize();
    for desc in [
        solid(Shape::Box, Motion::Fixed, v(8.0, 8.0, 1.0), v(0.0, 0.0, -0.5), Quat::IDENTITY),
        solid(Shape::Box, Motion::Dynamic, v(0.6, 0.4, 0.4), v(-1.0, 0.0, 0.5), q),
        solid(Shape::Sphere, Motion::Dynamic, Vec3::splat(0.5), v(0.0, 1.0, 0.6), Quat::IDENTITY),
    ] {
        world.create_body(&desc).unwrap();
    }
    let mut mat = SoftBodyDesc::default();
    for i in 0..16u32 {
        let (x, y) = (i % 4, i / 4);
        let position = v(0.8 + x as f32 * 0.3, y as f32 * 0.3 - 0.4, 0.9);
        mat.nodes.push(SoftNodeDesc::new(position, if x == 0 { 0.0 } else { 0.5 }));
        if x < 3 {
            mat.edges.push([i, i + 1]);
        }
        if y < 3 {
            mat.edges.push([i, i + 4]);
        }
        if x < 3 && y < 3 {
            mat.edges.push([i, i + 5]);
            mat.surface.push([i, i + 1, i + 5]);
            mat.surface.push([i, i + 5, i + 4]);
        }
    }
    world.create_mesh(mat).unwrap();
    for i in 0..4 {
        let desc = GrainDesc {
            position: v(-0.4 + 0.2 * i as f32, -1.2, 0.3),
            radius: 0.07,
            material: GrainMaterial {
                normal_stiffness: 4000.0,
                tangent_stiffness: 2000.0,
                normal_damping: 5.0,
                tangent_damping: 3.0,
                friction: 0.5,
            },
            ..Default::default()
        };
        world.create_grain(&desc).unwrap();
    }
}

fn material(world: &mut PhysicsWorld) {
    let ground =
        solid(Shape::Box, Motion::Fixed, v(3.0, 3.0, 0.4), v(0.0, 0.0, -0.2), Quat::IDENTITY);
    world.create_body(&ground).unwrap();
    let points = (0..180)
        .map(|i| MpmPoint {
            position: v(
                (i % 6) as f32 * 0.08 - 0.2,
                (i / 6 % 6) as f32 * 0.08 - 0.2,
                0.05 + (i / 36) as f32 * 0.08,
            ),
            mass: 0.5,
            rest_volume: 0.000512,
            material: MpmMaterial {
                shear_modulus: 400.0,
                lame_lambda: 2000.0,
                ..Default::default()
            },
            ..Default::default()
        })
        .collect();
    let grid = MpmGrid { origin: v(-1.0, -1.0, -0.6), size: [16; 3], spacing: 0.16 };
    world.create_mpm(grid, points).unwrap();
}

fn state(world: &PhysicsWorld) -> Vec<f32> {
    let mut out = Vec::new();
    for body in world.bodies().into_iter().filter_map(|id| world.body(id)) {
        out.extend([body.position, body.velocity]);
    }
    for grain in world.grains().into_iter().filter_map(|id| world.grain(id)) {
        out.extend([grain.position, grain.velocity]);
    }
    for mesh in world.meshes().into_iter().filter_map(|id| world.mesh(id)) {
        out.extend(mesh.nodes().iter().map(|node| node.position));
    }
    for material in world.mpm_bodies().into_iter().filter_map(|id| world.mpm(id)) {
        out.extend(material.points().iter().map(|point| point.position));
    }
    out.into_iter().flat_map(|vector| vector.to_array()).collect()
}

/// Kind and index as the archived pointer numbers them.
fn code(world: &PhysicsWorld, target: PointerTarget) -> [f32; 2] {
    let body = |id| world.bodies().iter().position(|other| *other == id).unwrap() as u32;
    let (kind, index) = match target {
        PointerTarget::Body(id) => (1, body(id)),
        PointerTarget::Node(_, index) => (2, index),
        PointerTarget::FixedBody(id) => (3, body(id)),
        PointerTarget::FixedNode(_, index) => (4, index),
        PointerTarget::Surface(_, index) => (5, index),
        PointerTarget::Grain(id) => {
            (6, world.grains().iter().position(|other| *other == id).unwrap() as u32)
        }
        PointerTarget::Material(_, index) => (7, index),
    };
    [kind as f32, index as f32]
}

fn ray(eye: Vec3, at: Vec3) -> PointerRay {
    PointerRay::new(eye, at - eye)
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (index, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance, "{label}, value {index}: {a} instead of {b}");
    }
}

#[test]
fn rays_hit_what_the_archived_pointer_hits() {
    let mut expected = lines("pick");
    let mut kinds = [0; 8];
    for build in [objects, material] {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        build(&mut world);
        for i in 0..24 {
            for j in 0..16 {
                let through = v(-1.5 + 0.14 * i as f32, -1.6 + 0.2 * j as f32, 0.4);
                let hit = world.pick(ray(v(0.3, -4.0, 5.0), through), 0.08).unwrap();
                let expected = expected.next().unwrap();
                kinds[expected[0] as usize] += 1;
                let label = format!("ray {i} {j}");
                let Some(hit) = hit else {
                    assert_eq!(expected, [0.0, -1.0], "{label}");
                    continue;
                };
                assert_eq!(code(&world, hit.target), expected[..2], "{label}");
                let mut actual = [hit.point.to_array(), hit.local.to_array()].concat();
                actual.push(hit.distance);
                assert_close(&actual, &expected[2..], 2.0e-6, &label);
            }
        }
    }
    assert!(kinds.iter().all(|count| *count > 0), "{kinds:?}");
}

#[test]
fn drags_follow_the_archived_pointer() {
    let mut states = lines("state");
    let cases: [(fn(&mut PhysicsWorld), u32, Vec3); 4] = [
        (objects, 480, v(-1.1, 0.0, 0.6)),
        (objects, 480, v(1.7, 0.2, 0.9)),
        (objects, 480, v(-0.2, -1.2, 0.3)),
        (material, 240, v(0.0, 0.0, 0.35)),
    ];
    for ((build, rate, at), header) in cases.into_iter().zip(lines("drag")) {
        let config = WorldConfig { timestep: f64::from(rate).recip(), ..Default::default() };
        let mut world = PhysicsWorld::new(config).unwrap();
        build(&mut world);
        let mut pointer = WorldPointer::new();
        let eye = v(0.0, -4.0, 5.0);
        pointer.begin(&mut world, ray(eye, at), PointerSettings::default()).unwrap();
        let target = pointer.selection().unwrap().target;
        assert_eq!([rate as f32, code(&world, target)[0]], header[..]);
        assert!(target.is_movable() && pointer.is_holding());
        for step in 0..160 {
            if step == 5 {
                pointer.move_to(ray(eye, at + v(0.2, 0.1, 0.5))).unwrap();
            }
            if step == 120 {
                pointer.release(&mut world);
            }
            pointer.advance(&mut world, 1.0 / rate as f32).unwrap();
            world.step().unwrap();
            if step % 40 == 39 {
                let expected = states.next().unwrap();
                assert_eq!(expected[0], step as f32 + 1.0);
                assert_close(&state(&world), &expected[1..], 2.0e-6, &format!("{target:?} {step}"));
            }
        }
    }
}

#[test]
fn the_pointer_lets_go_of_what_disappears_and_refuses_bad_input() {
    let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
    objects(&mut world);
    let eye = v(0.0, -4.0, 5.0);
    let mut pointer = WorldPointer::new();
    // The floor stops the pointer without giving way.
    pointer
        .begin(&mut world, ray(eye, v(-3.0, 0.0, 0.0)), PointerSettings::default())
        .unwrap();
    assert!(matches!(pointer.selection().unwrap().target, PointerTarget::FixedBody(_)));
    assert!(!pointer.is_holding());

    pointer
        .begin(&mut world, ray(eye, v(-1.1, 0.0, 0.6)), PointerSettings::default())
        .unwrap();
    let PointerTarget::Body(body) = pointer.selection().unwrap().target else { panic!() };
    world.remove_body(body);
    pointer.advance(&mut world, 0.01).unwrap();
    assert!(pointer.selection().is_none() && !pointer.is_holding());

    let settings = PointerSettings { stiffness: 0.0, ..Default::default() };
    assert!(pointer.begin(&mut world, ray(eye, Vec3::ZERO), settings).is_err());
    assert!(world.pick(PointerRay::new(eye, Vec3::ZERO), 0.08).is_err());
    assert!(world.pick(PointerRay::new(v(f32::NAN, 0.0, 0.0), eye), 0.08).is_err());
}
