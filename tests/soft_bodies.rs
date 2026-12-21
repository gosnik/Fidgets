//! XPBD soft bodies and the AVBD cord against the archived C++ solvers.

use std::{collections::HashSet, sync::OnceLock};

use fidgets_physics::{
    cpu::{
        AvbdCord, ElasticLattice, LatticeShape, NodeTarget, SoftBody, SoftBodyDesc, SoftNodeDesc,
        SurfaceTarget, Vec3,
    },
    CordWorld, GpuContext, Platen, Settings, SoftSettings, SoftSnapshot, SoftWorld, SurfaceLimit,
    WorldStatus,
};

/// Lines of the reference output that start with these words.
fn reference(name: &str) -> impl Iterator<Item = Vec<f32>> + '_ {
    include_str!("reference/soft.txt")
        .lines()
        .filter_map(move |line| line.strip_prefix(name)?.strip_prefix(' '))
        .map(|line| line.split_whitespace().map(|word| word.parse().unwrap()).collect())
}

/// Values that follow the step number.
fn check(actual: impl IntoIterator<Item = f32>, expected: &[f32], label: &str) {
    let actual: Vec<_> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len(), "{label}");
    let worst = actual.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(worst < 2.0e-5, "{label}: off by {worst}");
}

fn flat(points: impl IntoIterator<Item = Vec3>) -> Vec<f32> {
    points.into_iter().flat_map(|point| point.to_array()).collect()
}

fn shapes() -> impl Iterator<Item = LatticeShape> {
    LatticeShape::LATTICES.into_iter().chain([LatticeShape::Press])
}

#[test]
fn every_lattice_follows_the_archived_trajectory() {
    let counts: Vec<_> = reference("lattice").collect();
    let states: Vec<_> = reference("state").collect();
    let surfaces: Vec<_> = reference("surface").collect();
    let direction = Vec3::new(0.0, 1.0, -0.1);
    let direction = direction / direction.length();
    for (index, shape) in shapes().enumerate() {
        let mut lattice = ElasticLattice::new(shape);
        let description = lattice.body().description().clone();
        let sizes = [
            description.nodes.len(),
            description.edges.len(),
            description.tetrahedra.len(),
            description.surface.len(),
        ];
        assert_eq!(sizes.map(|size| size as f32), counts[index][1..], "{shape:?}");
        for step in 0..90 {
            let free = lattice.body().nodes()[sizes[0] / 2 + 1].position;
            match step {
                20 => {
                    lattice.begin_grab(free - direction * 5.0, direction);
                }
                30 => {
                    lattice.move_grab(free + Vec3::new(0.5, 0.0, 0.4) - direction * 5.0, direction)
                }
                60 => lattice.grab = None,
                _ => {}
            }
            if lattice.is_press() {
                lattice.platen = 1.7 - 0.01 * step as f32;
            }
            lattice.step();
            if step % 30 == 29 {
                let expected = &states[3 * index + step / 30];
                assert_eq!(expected[0], step as f32 + 1.0);
                let nodes = lattice.body().nodes().iter().map(|node| node.position);
                check(flat(nodes), &expected[1..], &format!("{shape:?} {step}"));
            }
        }
        let surface = lattice.surface();
        assert_eq!(surface.len(), 3 * sizes[3]);
        let corners = surface[..6].iter().flat_map(|vertex| [vertex.position, vertex.normal]);
        let expected: Vec<_> = surfaces[index].clone();
        let worst =
            flat(corners).iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 2.0e-4, "{shape:?}: {worst}");
    }
}

/// A single tetrahedron with one fixed corner and mixed materials.
fn tetrahedron() -> SoftBodyDesc {
    let node = |position: [f32; 3], velocity: [f32; 3], mass| SoftNodeDesc {
        position: position.into(),
        velocity: velocity.into(),
        mass,
    };
    SoftBodyDesc {
        nodes: vec![
            node([0.0; 3], [0.0; 3], 0.0),
            node([1.0, 0.0, 0.0], [0.5, 0.0, 0.0], 0.5),
            node([0.0, 1.0, 0.0], [0.0, 0.1, 0.0], 1.0),
            node([0.0, 0.0, 1.0], [0.0; 3], 2.0),
        ],
        edges: vec![[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
        tetrahedra: vec![[0, 1, 2, 3]],
        surface: vec![[1, 2, 3]],
        edge_compliances: vec![0.001, 0.0002, 0.0, 0.0005, 0.0003, 0.01],
        ..Default::default()
    }
}

fn surface_target() -> SurfaceTarget {
    SurfaceTarget {
        nodes: [1, 2, 3],
        weights: [0.2, 0.3, 0.5],
        normal: Vec3::ONE / 3.0_f32.sqrt(),
        limit: 0.5,
        stiffness: 1.0e4,
        lambda: 0.0,
        tangent_position: Vec3::splat(0.3),
        max_tangent_multiplier: 1.0e-3,
        tangent_lambda: Vec3::ZERO,
    }
}

const FORCES: [[f32; 3]; 4] = [[1.0, 2.0, 3.0], [0.0, 0.5, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 1.0]];

#[test]
fn targets_contacts_and_forces_follow_the_archived_domain() {
    let mut body = SoftBody::new(tetrahedron()).unwrap();
    let dt = 1.0 / 120.0;
    let mut expected = reference("domain");
    for step in 0..40 {
        let mut targets = [NodeTarget::new(3, Vec3::new(0.2, 0.1, 1.1), 200.0)];
        let mut contacts = [surface_target()];
        body.predict(dt, Vec3::new(0.0, 0.0, -4.0), Some(&FORCES.map(Vec3::from))).unwrap();
        // A second solve starts over from the same prediction.
        body.solve(dt, 12, &mut targets, &mut contacts).unwrap();
        body.solve(dt, 5, &mut targets, &mut contacts).unwrap();
        body.finish(dt, 0.15).unwrap();
        if step == 0 || step == 39 {
            let mut values =
                flat(body.nodes().iter().flat_map(|node| [node.position, node.velocity]));
            values.extend(targets[0].lambda.to_array());
            values.extend(contacts[0].tangent_lambda.to_array());
            values.push(contacts[0].lambda);
            check(values, &expected.next().unwrap()[1..], &format!("step {step}"));
        }
    }
}

#[test]
fn invalid_soft_bodies_are_refused() {
    type Edit = fn(&mut SoftBodyDesc);
    let edits: [Edit; 8] = [
        |body| body.nodes.clear(),
        |body| body.nodes[0].velocity.x = 1.0,
        |body| body.nodes[1].mass = f32::NAN,
        |body| body.edges[0] = [1, 1],
        |body| body.edges[0] = [1, 9],
        |body| body.nodes[1].position = Vec3::ZERO,
        |body| body.volume_compliance = -1.0,
        |body| body.edge_compliances.truncate(3),
    ];
    for (index, edit) in edits.into_iter().enumerate() {
        let mut body = tetrahedron();
        edit(&mut body);
        assert!(SoftBody::new(body).is_err(), "edit {index}");
    }
}

#[test]
fn the_cord_follows_the_archived_trajectory() {
    let mut cord = AvbdCord::default();
    let mut expected = reference("cord");
    for step in 0..240 {
        cord.target = (60..150).contains(&step).then_some(Vec3::new(0.3, 0.4, 1.6));
        cord.step();
        if step % 60 == 59 {
            let positions = (0..AvbdCord::COUNT).map(|index| cord.position(index));
            check(flat(positions), &expected.next().unwrap()[1..], &format!("step {step}"));
        }
    }
}

fn context() -> &'static GpuContext {
    static CONTEXT: OnceLock<GpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        pollster::block_on(GpuContext::request())
            .unwrap_or_else(|error| panic!("a headless wgpu adapter is required: {error}"))
            .0
    })
}

/// Put constraints in the order the GPU solves them, so both solvers take the
/// same path.
fn in_gpu_order(mut description: SoftBodyDesc) -> SoftBodyDesc {
    let world = SoftWorld::new(context(), SoftSettings::default(), &description, &[], &[]).unwrap();
    let order: Vec<_> = world.edge_colors().concat();
    assert_eq!(order.len(), description.edges.len());
    let reorder = |values: &[f32]| -> Vec<f32> {
        if values.is_empty() {
            Vec::new()
        } else {
            order.iter().map(|&i| values[i as usize]).collect()
        }
    };
    description.edge_compliances = reorder(&description.edge_compliances);
    description.edges = order.iter().map(|&index| description.edges[index as usize]).collect();
    let order = world.volume_colors().concat();
    description.tetrahedra =
        order.iter().map(|&index| description.tetrahedra[index as usize]).collect();
    description
}

fn worst(gpu: &SoftSnapshot, cpu: &SoftBody) -> [f32; 2] {
    assert_eq!(gpu.status, WorldStatus::Ready);
    assert_eq!(gpu.nodes.len(), cpu.nodes().len());
    gpu.nodes.iter().zip(cpu.nodes()).fold([0.0; 2], |[x, v], (a, b)| {
        [
            x.max((Vec3::from(a.position) - b.position).length()),
            v.max((Vec3::from(a.velocity) - b.velocity).length()),
        ]
    })
}

#[test]
fn gpu_colors_share_no_node() {
    let description = grid([9, 9, 9], 0.2);
    let world = SoftWorld::new(context(), SoftSettings::default(), &description, &[], &[]).unwrap();
    // One color must need several workgroups for this scene to mean anything.
    assert!(world.edge_colors()[0].len() > 128 && world.volume_colors()[0].len() > 128);
    for color in world.edge_colors() {
        let mut seen = HashSet::new();
        assert!(color.iter().flat_map(|&i| description.edges[i as usize]).all(|n| seen.insert(n)));
    }
    for color in world.volume_colors() {
        let mut seen = HashSet::new();
        assert!(color
            .iter()
            .flat_map(|&i| description.tetrahedra[i as usize])
            .all(|n| seen.insert(n)));
    }
}

/// A free block of unit-mass nodes, larger than any archived lattice.
fn grid([nx, ny, nz]: [u32; 3], spacing: f32) -> SoftBodyDesc {
    let mut body = SoftBodyDesc::default();
    for index in 0..nx * ny * nz {
        let [x, y, z] = [index % nx, index / nx % ny, index / nx / ny];
        let position = Vec3::new(x as f32, y as f32, z as f32) * spacing;
        body.nodes.push(SoftNodeDesc::new(position, 1.0));
        if x + 1 < nx && y + 1 < ny && z + 1 < nz {
            let corner = |k: u32| index + (k & 1) + nx * (k >> 1 & 1) + nx * ny * (k >> 2 & 1);
            for tet in
                [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
            {
                body.tetrahedra.push(tet.map(corner));
            }
        }
    }
    let mut seen = HashSet::new();
    for tet in &body.tetrahedra {
        for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            let edge = [tet[a].min(tet[b]), tet[a].max(tet[b])];
            if seen.insert(edge) {
                body.edges.push(edge);
            }
        }
    }
    body
}

#[test]
fn gpu_lattices_follow_the_cpu_solver() {
    for shape in shapes() {
        let description = in_gpu_order(shape.description());
        let press = shape == LatticeShape::Press;
        let mut cpu = ElasticLattice::from_body(shape, SoftBody::new(description.clone()).unwrap());
        let settings = SoftWorld::lattice(context(), shape).unwrap().settings();
        let mut gpu = SoftWorld::new(context(), settings, &description, &[], &[]).unwrap();
        let held = description.nodes.iter().rposition(|node| node.mass > 0.0).unwrap();
        for step in 0..60 {
            if step == 10 {
                let target = description.nodes[held].position + Vec3::new(0.3, 0.2, 0.2);
                cpu.grab = Some((held, target));
                gpu.set_grab(Some((held, target.to_array()))).unwrap();
            }
            if step == 40 {
                cpu.grab = None;
                gpu.set_grab(None).unwrap();
            }
            if press {
                cpu.platen = 1.7 - 0.01 * step as f32;
                let platen = Platen { height: cpu.platen, half_extents: [1.85, 1.1] };
                gpu.set_platen(Some(platen)).unwrap();
            }
            cpu.step();
            gpu.advance(1).unwrap();
        }
        let snapshot = gpu.snapshot().unwrap();
        assert_eq!(snapshot.completed_steps, 60);
        let [position, velocity] = worst(&snapshot, cpu.body());
        assert!(position < 2.0e-4 && velocity < 1.0e-2, "{shape:?}: {position} {velocity}");
    }
}

#[test]
fn gpu_targets_contacts_and_forces_follow_the_cpu_solver() {
    let description = in_gpu_order(tetrahedron());
    let step = Settings { iterations: 7, ..SoftSettings::default().step };
    let settings = SoftSettings { step, damping: 0.15, ..Default::default() };
    let mut gpu = SoftWorld::new(context(), settings, &description, &[3], &[[1, 2, 3]]).unwrap();
    let mut cpu = SoftBody::new(description).unwrap();
    let mut target = [NodeTarget::new(3, Vec3::new(0.2, 0.1, 1.1), 200.0)];
    let mut contact = [surface_target()];
    gpu.set_target(0, Some((target[0].position.to_array(), 200.0))).unwrap();
    gpu.set_surface_limit(
        0,
        Some(SurfaceLimit {
            weights: contact[0].weights,
            stiffness: contact[0].stiffness,
            normal: contact[0].normal.to_array(),
            limit: contact[0].limit,
            anchor: contact[0].tangent_position.to_array(),
            max_tangent_multiplier: contact[0].max_tangent_multiplier,
        }),
    )
    .unwrap();
    gpu.set_forces(&FORCES).unwrap();
    let dt = settings.step.dt;
    for _ in 0..40 {
        cpu.predict(dt, Vec3::new(0.0, 0.0, -4.0), Some(&FORCES.map(Vec3::from))).unwrap();
        cpu.solve(dt, 7, &mut target, &mut contact).unwrap();
        cpu.finish(dt, 0.15).unwrap();
    }
    gpu.advance(40).unwrap();
    let snapshot = gpu.snapshot().unwrap();
    let [position, velocity] = worst(&snapshot, &cpu);
    assert!(position < 2.0e-5 && velocity < 2.0e-3, "{position} {velocity}");
    let expected = target[0].lambda / (dt * dt);
    let force = Vec3::from(snapshot.target_forces[0]);
    assert!((force - expected).length() < 0.01 * expected.length(), "{force} {expected}");
    let expected = (contact[0].tangent_lambda - contact[0].normal * contact[0].lambda) / (dt * dt);
    assert!(contact[0].lambda > 0.0, "the scene must touch the plane");
    let force = Vec3::from(snapshot.surface_forces[0]);
    assert!((force - expected).length() < 0.01 * expected.length(), "{force} {expected}");
}

#[test]
fn a_large_block_keeps_its_momentum_and_volume() {
    let mut description = in_gpu_order(grid([10, 10, 10], 0.1));
    // The default compliance is soft for elements this small.
    description.volume_compliance = 0.0;
    // Twist about the center, with drift.
    for node in &mut description.nodes {
        let arm = node.position - Vec3::splat(0.45);
        node.velocity = Vec3::new(0.3, -0.2, 0.1) + Vec3::Z.cross(arm) * (2.0 * arm.z);
    }
    let settings = SoftSettings {
        step: Settings { gravity: [0.0; 3], ..SoftSettings::default().step },
        damping: 0.0,
        ..Default::default()
    };
    let moments = |nodes: &[(Vec3, Vec3)]| {
        nodes.iter().fold((Vec3::ZERO, Vec3::ZERO), |(p, l), &(x, v)| (p + v, l + x.cross(v)))
    };
    let volume = |nodes: &[(Vec3, Vec3)]| -> f32 {
        let one = |tet: &[u32; 4]| {
            let [a, b, c, d] = tet.map(|node| nodes[node as usize].0);
            (b - a).dot((c - a).cross(d - a)) / 6.0
        };
        description.tetrahedra.iter().map(one).sum()
    };
    let start: Vec<_> =
        description.nodes.iter().map(|node| (node.position, node.velocity)).collect();
    let mut gpu = SoftWorld::new(context(), settings, &description, &[], &[]).unwrap();
    gpu.advance(120).unwrap();
    let snapshot = gpu.snapshot().unwrap();
    assert_eq!((snapshot.status, snapshot.completed_steps), (WorldStatus::Ready, 120));
    let end: Vec<_> =
        snapshot.nodes.iter().map(|node| (node.position.into(), node.velocity.into())).collect();
    let (p0, l0) = moments(&start);
    let (p1, l1) = moments(&end);
    assert!((p1 - p0).length() < 2.0e-3 * p0.length(), "{p0} {p1}");
    assert!((l1 - l0).length() < 1.0e-2 * p0.length(), "{l0} {l1}");
    let mut cpu = SoftBody::new(description.clone()).unwrap();
    for _ in 0..120 {
        cpu.predict(settings.step.dt, Vec3::ZERO, None).unwrap();
        cpu.solve(settings.step.dt, settings.step.iterations, &mut [], &mut []).unwrap();
        cpu.finish(settings.step.dt, 0.0).unwrap();
    }
    let [position, velocity] = worst(&snapshot, &cpu);
    assert!(position < 1.0e-4 && velocity < 2.0e-3, "{position} {velocity}");
    let change = volume(&end) / volume(&start) - 1.0;
    assert!(change.abs() < 2.0e-4, "{change}");
    let drift: Vec3 =
        end.iter().zip(&start).map(|(a, b)| a.0 - b.0).sum::<Vec3>() / end.len() as f32;
    assert!((drift - Vec3::new(0.3, -0.2, 0.1)).length() < 2.0e-3, "{drift}");
}

#[test]
fn a_rejected_step_changes_nothing_until_reset() {
    let description = tetrahedron();
    let settings = SoftSettings { max_speed: 3.0, ..Default::default() };
    let mut gpu = SoftWorld::new(context(), settings, &description, &[1], &[]).unwrap();
    gpu.advance(5).unwrap();
    let accepted = gpu.snapshot().unwrap();
    assert_eq!((accepted.status, accepted.completed_steps), (WorldStatus::Ready, 5));
    gpu.set_target(0, Some(([50.0, 0.0, 0.0], 1.0e6))).unwrap();
    gpu.advance(3).unwrap();
    let rejected = gpu.snapshot().unwrap();
    assert_eq!((rejected.status, rejected.completed_steps), (WorldStatus::Rejected, 5));
    assert_eq!(rejected.nodes, accepted.nodes);
    assert_eq!(rejected.target_forces, accepted.target_forces);
    gpu.set_target(0, None).unwrap();
    gpu.reset();
    gpu.advance(5).unwrap();
    assert_eq!(gpu.snapshot().unwrap(), accepted);
}

#[test]
fn invalid_soft_world_inputs_are_refused() {
    let description = tetrahedron();
    let settings = SoftSettings::default();
    assert!(SoftWorld::new(context(), settings, &description, &[4], &[]).is_err());
    assert!(SoftWorld::new(context(), settings, &description, &[], &[[1, 1, 2]]).is_err());
    let bad = SoftSettings { damping: f32::NAN, ..settings };
    assert!(SoftWorld::new(context(), bad, &description, &[], &[]).is_err());
    let mut gpu = SoftWorld::new(context(), settings, &description, &[0], &[]).unwrap();
    assert!(gpu.set_target(1, None).is_err());
    assert!(gpu.set_target(0, Some(([0.0; 3], -1.0))).is_err());
    assert!(gpu.set_surface_limit(0, None).is_err());
    assert!(gpu.set_grab(Some((4, [0.0; 3]))).is_err());
    assert!(gpu.set_forces(&[[0.0; 3]; 3]).is_err());
}

#[test]
fn the_gpu_cord_follows_the_archived_trajectory() {
    let mut cord = CordWorld::new(context());
    cord.advance(60);
    for (index, expected) in reference("cord").enumerate() {
        let snapshot = cord.snapshot().unwrap();
        assert_eq!(
            (snapshot.status, snapshot.completed_steps),
            (WorldStatus::Ready, 60 * (index as u32 + 1))
        );
        let worst = snapshot
            .positions
            .as_flattened()
            .iter()
            .zip(&expected[1..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst < 2.0e-3, "after {} steps: {worst}", expected[0]);
        // The archived run holds the cord from step 60 to 150.
        match index {
            0 => {
                cord.set_target(Some([0.3, 0.4, 1.6])).unwrap();
                cord.advance(60);
            }
            1 => {
                cord.advance(30);
                cord.set_target(None).unwrap();
                cord.advance(30);
            }
            _ => cord.advance(60),
        }
    }
    cord.reset();
    cord.advance(60);
    let again = cord.snapshot().unwrap();
    assert_eq!(again.completed_steps, 60);
    let expected = reference("cord").next().unwrap();
    assert!((again.positions[16][2] - expected[1 + 3 * 16 + 2]).abs() < 2.0e-3);
}
