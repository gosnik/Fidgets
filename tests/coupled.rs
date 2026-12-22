//! Coupled GPU worlds against the scalar CPU world, which matches the archived
//! C++, and against conservation laws.

use std::sync::OnceLock;

use fidgets_physics::{
    cpu::{
        BodyDesc, BodyId, CollisionFilter, GrainDesc, GrainId, GrainMaterial, MeshId, Motion,
        MpmGrid, MpmId, MpmMaterial, MpmPoint, PhysicsWorld, PointerRay, PointerSettings, Quat,
        Shape, SoftBodyDesc, SoftCollision, SoftNodeDesc, StepFailure, Vec3, WorldConfig,
        WorldPointer,
    },
    Body, Collider, ColliderShape, CoupledMaterial, CoupledPointer, CoupledScene, CoupledSnapshot,
    CoupledSoftBody, CoupledTarget, CoupledWorld, Error, GpuContext, GrainPartner, GrainSettings,
    Impulse, ImpulsePoint, MaterialSettings, RobotGpuContext, RobotScene, Settings, SoftAttachment,
    SoftSettings, WorldStatus,
};

fn context() -> &'static RobotGpuContext {
    static CONTEXT: OnceLock<RobotGpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        let base = pollster::block_on(GpuContext::request()).unwrap().0;
        pollster::block_on(RobotGpuContext::new(&base)).unwrap()
    })
}

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// One scene for both worlds.
#[derive(Clone)]
struct Case {
    dt: f32,
    gravity: f32,
    iterations: u32,
    turns: u32,
    residual_limit: f32,
    bodies: Vec<BodyDesc>,
    soft: Vec<SoftBodyDesc>,
    /// Soft body, node, body and local anchor.
    attachments: Vec<(usize, u32, usize, Vec3)>,
    grains: Vec<GrainDesc>,
    points: Vec<MpmPoint>,
}

impl Default for Case {
    fn default() -> Self {
        Self {
            dt: 1.0 / 240.0,
            gravity: -4.0,
            iterations: 16,
            turns: 24,
            residual_limit: 0.0,
            bodies: Vec::new(),
            soft: Vec::new(),
            attachments: Vec::new(),
            grains: Vec::new(),
            points: Vec::new(),
        }
    }
}

struct Cpu {
    world: PhysicsWorld,
    bodies: Vec<BodyId>,
    meshes: Vec<MeshId>,
    grains: Vec<GrainId>,
    material: Option<MpmId>,
}

struct Gpu {
    world: CoupledWorld,
}

fn mass(body: &BodyDesc) -> f32 {
    let volume = match body.shape {
        Shape::Box => body.size.x * body.size.y * body.size.z,
        _ => std::f32::consts::PI / 6.0 * body.size.x.powi(3),
    };
    body.density * volume
}

fn rigid_body(desc: &BodyDesc) -> (Body, ColliderShape) {
    let half = desc.size * 0.5;
    let mass = if desc.motion == Motion::Dynamic { mass(desc) } else { 0.0 };
    let (moments, shape) = match desc.shape {
        Shape::Box => (
            v(
                half.y * half.y + half.z * half.z,
                half.x * half.x + half.z * half.z,
                half.x * half.x + half.y * half.y,
            ) / 3.0,
            ColliderShape::Box { half_extents: half.to_array() },
        ),
        _ => (
            Vec3::splat(0.4 * half.x * half.x),
            ColliderShape::Capsule { radius: half.x, half_length: 0.0 },
        ),
    };
    let body = Body {
        orientation: desc.rotation.normalize().to_array(),
        linear_velocity: desc.velocity.to_array(),
        angular_velocity: desc.angular_velocity.to_array(),
        principal_inertia: (moments * mass).to_array(),
        radius: half.length(),
        ..Body::sphere(desc.position.to_array(), 1.0, mass)
    };
    (body, shape)
}

impl Case {
    fn cpu(&self) -> Cpu {
        let mut world = PhysicsWorld::new(WorldConfig {
            timestep: f64::from(self.dt),
            gravity: self.gravity,
            iterations: self.iterations,
            damping: 0.0,
            max_step_halvings: 0,
            max_interface_residual: self.residual_limit,
            ..WorldConfig::default()
        })
        .unwrap();
        world.set_coupling_iterations(self.turns, 0.0).unwrap();
        world.set_surface_warm_starting(false);
        let bodies: Vec<_> = self.bodies.iter().map(|b| world.create_body(b).unwrap()).collect();
        let meshes: Vec<_> =
            self.soft.iter().map(|soft| world.create_mesh(soft.clone()).unwrap()).collect();
        for &(mesh, node, body, anchor) in &self.attachments {
            world.attach(meshes[mesh], node, bodies[body], anchor).unwrap();
        }
        let grains = self.grains.iter().map(|grain| world.create_grain(grain).unwrap()).collect();
        let material =
            (!self.points.is_empty()).then(|| world.create_mpm(GRID, self.points.clone()).unwrap());
        Cpu { world, bodies, meshes, grains, material }
    }

    fn gpu(&self) -> Gpu {
        self.gpu_with(|_| {}).unwrap()
    }

    fn gpu_with(&self, change: impl FnOnce(&mut CoupledScene<'_>)) -> Result<Gpu, Error> {
        let mut bodies = Vec::new();
        let mut colliders = Vec::new();
        let mut kinematic = Vec::new();
        let mut groups = Vec::new();
        for (index, desc) in self.bodies.iter().enumerate() {
            let (body, shape) = rigid_body(desc);
            bodies.push(body);
            let mut collider = Collider::new(Some(index), shape);
            collider.friction = desc.friction;
            collider.membership = desc.filter.category;
            collider.collision_mask = desc.filter.mask;
            groups.push(desc.filter.group);
            colliders.push(collider);
            if desc.motion == Motion::Kinematic {
                kinematic.push(index);
            }
        }
        let settings = Settings {
            dt: self.dt,
            gravity: [0.0, 0.0, self.gravity],
            iterations: self.iterations,
        };
        let mut attachments = vec![Vec::new(); self.soft.len()];
        for &(mesh, node, body, local_anchor) in &self.attachments {
            attachments[mesh].push(SoftAttachment { node, body, local_anchor });
        }
        let soft: Vec<_> = self
            .soft
            .iter()
            .zip(&attachments)
            .map(|(soft, attachments)| CoupledSoftBody {
                attachments,
                ..CoupledSoftBody::new(soft)
            })
            .collect();
        let mut scene = CoupledScene {
            soft: &soft,
            soft_settings: SoftSettings { step: settings, damping: 0.0, ..SoftSettings::default() },
            grains: (!self.grains.is_empty())
                .then(|| GrainSettings { damping: 0.0, ..GrainSettings::default() }),
            material: (!self.points.is_empty()).then_some(CoupledMaterial {
                settings: MaterialSettings::default(),
                grid: GRID,
                points: &self.points,
            }),
            coupling_iterations: self.turns,
            max_interface_residual: self.residual_limit,
            ..CoupledScene::new(RobotScene {
                settings,
                bodies: &bodies,
                colliders: &colliders,
                kinematic_bodies: &kinematic,
                collision_groups: &groups,
                ..RobotScene::default()
            })
        };
        change(&mut scene);
        let mut world = CoupledWorld::new(context(), &scene)?;
        for grain in &self.grains {
            world.grains().unwrap().create_grain(grain)?;
        }
        Ok(Gpu { world })
    }

    /// Largest differences of positions and velocities after `steps`.
    fn compare(&self, steps: u32) -> ([f32; 2], CoupledSnapshot, Cpu) {
        let (mut cpu, mut gpu) = (self.cpu(), self.gpu());
        gpu.world.advance(steps).unwrap();
        for _ in 0..steps {
            cpu.world.step().unwrap();
        }
        let snapshot = ready(&mut gpu.world);
        assert_eq!(snapshot.completed_steps, steps);
        let mut worst = [0.0f32; 2];
        let mut add = |position: Vec3, velocity: Vec3| {
            worst = [worst[0].max(position.length()), worst[1].max(velocity.length())];
        };
        for (id, body) in cpu.bodies.iter().zip(&snapshot.rigid.state.bodies) {
            let state = cpu.world.body(*id).unwrap();
            add(
                state.position - Vec3::from(body.position),
                state.velocity - Vec3::from(body.linear_velocity),
            );
            let turn = 1.0 - state.rotation.dot(Quat::from_array(body.orientation)).abs();
            let spin = state.angular_velocity - Vec3::from(body.angular_velocity);
            add(v(turn, 0.0, 0.0), spin * 0.1);
        }
        for (mesh, soft) in cpu.meshes.iter().zip(&snapshot.soft) {
            for (a, b) in cpu.world.mesh(*mesh).unwrap().nodes().iter().zip(&soft.nodes) {
                add(a.position - Vec3::from(b.position), a.velocity - Vec3::from(b.velocity));
            }
        }
        if let Some(grains) = &snapshot.grains {
            for (id, (_, b)) in cpu.grains.iter().zip(&grains.grains) {
                let a = cpu.world.grain(*id).unwrap();
                add(a.position - b.position, a.velocity - b.velocity);
                add(Vec3::ZERO, (a.angular_velocity - b.angular_velocity) * 0.05);
            }
        }
        if let (Some(id), Some(material)) = (cpu.material, &snapshot.material) {
            for (a, b) in cpu.world.mpm(id).unwrap().points().iter().zip(&material.points) {
                add(a.position - b.position, a.velocity - b.velocity);
            }
        }
        (worst, snapshot, cpu)
    }
}

fn ready(world: &mut CoupledWorld) -> CoupledSnapshot {
    let snapshot = world.snapshot().unwrap();
    assert_eq!((snapshot.status, snapshot.failure), (WorldStatus::Ready, None));
    snapshot
}

fn cube(size: Vec3, position: Vec3, density: f32) -> BodyDesc {
    BodyDesc { size, position, density, ..BodyDesc::default() }
}

fn ball(diameter: f32, position: Vec3, density: f32) -> BodyDesc {
    BodyDesc { shape: Shape::Sphere, ..cube(Vec3::splat(diameter), position, density) }
}

fn floor() -> BodyDesc {
    BodyDesc { motion: Motion::Fixed, ..cube(v(8.0, 8.0, 1.0), v(0.0, 0.0, -0.5), 1.0) }
}

fn grain(position: Vec3, radius: f32) -> GrainDesc {
    let material = GrainMaterial {
        normal_stiffness: 20000.0,
        tangent_stiffness: 8000.0,
        normal_damping: 15.0,
        tangent_damping: 8.0,
        friction: 0.5,
    };
    GrainDesc { position, radius, material, ..GrainDesc::default() }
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

/// Linear momentum, and angular momentum about the origin.
fn momentum(case: &Case, snapshot: &CoupledSnapshot) -> [Vec3; 2] {
    let mut total = [Vec3::ZERO; 2];
    let mut add = |mass: f32, position: Vec3, velocity: Vec3, spin: Vec3| {
        total[0] += velocity * mass;
        total[1] += position.cross(velocity) * mass + spin;
    };
    for (desc, body) in case.bodies.iter().zip(&snapshot.rigid.state.bodies) {
        if desc.motion == Motion::Dynamic {
            let inertia = Vec3::from(rigid_body(desc).0.principal_inertia);
            let rotation = Quat::from_array(body.orientation);
            let local = rotation.conjugate() * Vec3::from(body.angular_velocity);
            let spin = rotation * (inertia * local);
            add(mass(desc), body.position.into(), body.linear_velocity.into(), spin);
        }
    }
    for node in snapshot.soft.iter().flat_map(|soft| &soft.nodes) {
        if node.inverse_mass > 0.0 {
            add(1.0 / node.inverse_mass, node.position.into(), node.velocity.into(), Vec3::ZERO);
        }
    }
    for (_, grain) in snapshot.grains.iter().flat_map(|grains| &grains.grains) {
        add(grain.mass, grain.position, grain.velocity, grain.angular_velocity * grain.inertia);
    }
    for point in snapshot.material.iter().flat_map(|material| &material.points) {
        // The affine velocity carries spin of its own, which is left out.
        add(point.mass, point.position, point.velocity, Vec3::ZERO);
    }
    total
}

fn within(worst: [f32; 2], limits: [f32; 2]) {
    assert!(worst[0] < limits[0] && worst[1] < limits[1], "{worst:?} exceeds {limits:?}");
}

#[test]
fn attachments_match_the_cpu_solver() {
    let mut cloth = mat(4, 0.3, v(-0.45, -0.45, 1.5), false);
    cloth.collision = SoftCollision::Disabled;
    let case = Case {
        bodies: vec![
            cube(Vec3::splat(0.3), v(-0.45, -0.45, 1.3), 200.0),
            BodyDesc {
                motion: Motion::Kinematic,
                velocity: v(0.3, 0.0, 0.2),
                ..cube(Vec3::splat(0.2), v(0.45, 0.45, 1.6), 1.0)
            },
        ],
        soft: vec![cloth],
        attachments: vec![(0, 15, 1, v(0.0, 0.0, -0.1)), (0, 0, 0, v(0.0, 0.05, 0.15))],
        ..Case::default()
    };
    let (worst, snapshot, _) = case.compare(80);
    within(worst, [1.0e-3, 1.0e-2]);
    assert!(snapshot.interface_residual < 1.0e-6);
    // The nodes are where the bodies hold them.
    for &(_, node, body, anchor) in &case.attachments {
        let state = &snapshot.rigid.state.bodies[body];
        let held = Vec3::from(state.position) + Quat::from_array(state.orientation) * anchor;
        let node = Vec3::from(snapshot.soft[0].nodes[node as usize].position);
        assert!((held - node).length() < 1.0e-5);
    }
}

#[test]
fn a_hanging_weight_pulls_its_attachment_with_its_weight() {
    let mut rope = SoftBodyDesc { edge_compliance: 1.0e-5, ..SoftBodyDesc::default() };
    rope.nodes =
        vec![SoftNodeDesc::new(v(0.0, 0.0, 2.0), 0.0), SoftNodeDesc::new(v(0.0, 0.0, 1.5), 1.0)];
    rope.edges = vec![[0, 1]];
    let weight = cube(Vec3::splat(0.4), v(0.0, 0.0, 1.3), 100.0);
    let case = Case {
        bodies: vec![weight],
        soft: vec![rope],
        attachments: vec![(0, 1, 0, v(0.0, 0.0, 0.2))],
        ..Case::default()
    };
    let mut world = case.gpu().world;
    let mut mean = Vec3::ZERO;
    for _ in 0..40 {
        world.advance(3).unwrap();
        mean += ready(&mut world).soft[0].attachment_forces[0] / 40.0;
    }
    let expected = mass(&weight) * case.gravity;
    assert!((mean - v(0.0, 0.0, expected)).length() < 0.03 * -expected, "{mean} {expected}");
}

fn contact_case() -> Case {
    Case {
        bodies: vec![
            BodyDesc {
                velocity: v(0.3, 0.0, -1.0),
                angular_velocity: v(0.0, 2.0, 0.0),
                ..ball(0.4, v(0.03, 0.05, 1.25), 300.0)
            },
            BodyDesc {
                angular_velocity: v(0.0, 0.0, 1.0),
                rotation: Quat::from_xyzw(0.1, 0.05, 0.0, 1.0),
                ..cube(v(0.3, 0.3, 0.2), v(-0.4, 0.3, 1.15), 300.0)
            },
            BodyDesc {
                motion: Motion::Kinematic,
                velocity: v(0.0, 0.0, 0.5),
                angular_velocity: v(0.0, 3.0, 0.0),
                ..ball(0.3, v(0.4, -0.4, 0.7), 1.0)
            },
        ],
        soft: vec![mat(6, 0.3, v(-0.75, -0.75, 1.0), true)],
        ..Case::default()
    }
}

#[test]
fn soft_contacts_match_the_cpu_solver() {
    let case = contact_case();
    let mut touched = 0;
    for steps in [30, 90] {
        let (worst, snapshot, cpu) = case.compare(steps);
        within(worst, [1.0e-3, 1.5e-2]);
        assert!(snapshot.interface_residual < 1.0e-6);
        let expected = cpu.world.surface_contacts();
        assert_eq!(snapshot.surface_contacts.len(), expected.len());
        touched = expected.len();
        // Forces agree body by body.
        for (index, id) in cpu.bodies.iter().enumerate() {
            let a: Vec3 = expected
                .iter()
                .filter(|contact| contact.body == *id)
                .map(|contact| contact.normal * contact.normal_force + contact.tangential_force)
                .sum();
            let contacts = snapshot.surface_contacts.iter();
            let b: Vec3 = contacts.filter(|c| c.collider == index).map(|c| c.force).sum();
            assert!((a - b).length() < 1.0 + 0.05 * a.length(), "{a} {b}");
        }
    }
    assert!(touched > 6, "both faces of the box must touch: {touched}");
}

#[test]
fn several_soft_bodies_keep_apart_and_match_the_cpu_solver() {
    let sheet = |x: f32, collision, friction, filter| SoftBodyDesc {
        collision,
        friction,
        filter,
        ..mat(5, 0.25, v(x - 0.5, -0.5, 1.0), true)
    };
    let any = CollisionFilter::default();
    // Slippery and soft, rough with one stiff edge, only for balls, and one
    // that some bodies ignore.
    let mut slick = sheet(-3.0, SoftCollision::FrictionalShapes, 0.05, any);
    slick.edge_compliance = 1.0e-3;
    let mut rough = sheet(-1.5, SoftCollision::FrictionalShapes, 1.5, any);
    rough.edge_compliances = vec![1.0e-4; rough.edges.len()];
    rough.edge_compliances[20] = 1.0e-7;
    let round = sheet(0.0, SoftCollision::FrictionlessSpheres, 0.9, any);
    let picky = CollisionFilter { mask: 2, ..any };
    let picky = sheet(1.5, SoftCollision::FrictionalSpheres, 0.7, picky);
    let mut strand = SoftBodyDesc { edge_compliance: 1.0e-4, ..SoftBodyDesc::default() };
    for x in [-3.0, -2.6, -2.2] {
        strand.nodes.push(SoftNodeDesc::new(v(x, 0.0, 1.9), 0.5));
    }
    strand.edges = vec![[0, 1], [1, 2]];
    let slide = v(0.8, 0.1, -0.6);
    let brick = |x: f32| BodyDesc {
        velocity: slide,
        ..cube(v(0.3, 0.3, 0.2), v(x - 0.1, 0.02, 1.15), 200.0)
    };
    let drop = |x: f32, category| BodyDesc {
        velocity: slide,
        filter: CollisionFilter { category, ..any },
        ..ball(0.3, v(x - 0.1, 0.03, 1.2), 200.0)
    };
    let case = Case {
        bodies: vec![
            brick(-3.0),
            brick(-1.5),
            brick(0.0),
            drop(0.05, 1),
            drop(1.5, 2),
            BodyDesc { position: v(1.7, -0.3, 1.3), ..drop(1.5, 1) },
        ],
        soft: vec![slick, rough, round, picky, strand],
        attachments: vec![(4, 0, 0, v(0.0, 0.0, 0.75)), (4, 2, 0, v(0.8, 0.0, 0.75))],
        ..Case::default()
    };
    // The third brick would overlap the ball next to it.
    let case = Case {
        bodies: case
            .bodies
            .iter()
            .enumerate()
            .map(|(index, body)| match index {
                2 => BodyDesc { position: v(-0.3, -0.3, 1.15), ..*body },
                _ => *body,
            })
            .collect(),
        ..case
    };
    for steps in [40, 80] {
        let (worst, snapshot, cpu) = case.compare(steps);
        within(worst, [1.0e-3, 1.5e-2]);
        let contacts = cpu.world.surface_contacts();
        assert_eq!(snapshot.surface_contacts.len(), contacts.len());
        for (soft, mesh) in cpu.meshes.iter().enumerate() {
            for (collider, body) in cpu.bodies.iter().enumerate() {
                let expected =
                    contacts.iter().filter(|c| c.mesh == *mesh && c.body == *body).count();
                let mine = snapshot.surface_contacts.iter();
                let mine = mine.filter(|c| c.soft == soft && c.collider == collider);
                assert_eq!(mine.clone().count(), expected, "{soft} {collider}");
                for contact in mine {
                    let nodes = case.soft[soft].surface[contact.triangle as usize];
                    assert_eq!(contact.nodes, nodes);
                }
                let touches = [(0, 0), (1, 1), (2, 3), (3, 4)].contains(&(soft, collider));
                if steps == 40 {
                    assert_eq!(expected > 0, touches, "{soft} {collider}");
                }
            }
        }
    }
    let (_, snapshot, _) = case.compare(40);
    // The rough sheet slows its brick more than the slippery one.
    let speed = |body: usize| snapshot.rigid.state.bodies[body].linear_velocity[0];
    assert!(speed(1) < speed(0) - 0.1, "{} {}", speed(1), speed(0));
    // The filtered ball falls on through its sheet, and so does the brick.
    let (_, late, _) = case.compare(80);
    let height = |body: usize| late.rigid.state.bodies[body].position[2];
    assert!(height(4) > 0.95 && height(5) < 0.9 && height(2) < 0.8);
    assert!(snapshot.soft[4].attachment_forces.iter().all(|force| force.length() > 0.01));
}

#[test]
fn targets_and_the_pointer_move_only_their_own_soft_body() {
    let sheets: Vec<_> = [-1.5, 0.0, 1.5].map(|x| mat(3, 0.3, v(x, 0.0, 1.0), false)).into();
    let slots: [&[u32]; 3] = [&[0], &[2, 8], &[4]];
    let soft: Vec<_> = sheets
        .iter()
        .zip(slots)
        .map(|(sheet, target_nodes)| CoupledSoftBody {
            target_nodes,
            ..CoupledSoftBody::new(sheet)
        })
        .collect();
    let settings = Settings { gravity: [0.0; 3], ..Settings::default() };
    let rigid = RobotScene { settings, ..RobotScene::default() };
    let scene = CoupledScene { soft: &soft, ..CoupledScene::new(rigid) };
    let mut world = CoupledWorld::new(context(), &scene).unwrap();
    let start = ready(&mut world).soft;
    // Node 8 is the second slot of the second sheet.
    let goal = Vec3::from(start[1].nodes[8].position) + v(0.0, 0.0, 0.3);
    world.set_soft_target(1, 1, Some((goal.to_array(), 2000.0))).unwrap();
    assert!(world.set_soft_target(1, 2, None).is_err());
    assert!(world.set_soft_target(3, 0, None).is_err());
    let height = |state: &CoupledSnapshot, soft: usize, node: usize| {
        state.soft[soft].nodes[node].position[2]
    };
    world.advance(30).unwrap();
    let pulled = ready(&mut world);
    assert!(height(&pulled, 1, 8) > 1.1);
    // Nothing but rounding moves the others.
    let still = |state: &CoupledSnapshot, soft: usize| {
        state.soft[soft]
            .nodes
            .iter()
            .zip(&start[soft].nodes)
            .all(|(a, b)| Vec3::from(a.position).distance(b.position.into()) < 1.0e-6)
    };
    assert!(still(&pulled, 0) && still(&pulled, 2));
    world.set_soft_target(1, 1, None).unwrap();

    // Grab the middle node of the third sheet from above and drag it.
    let down = |x: f32, y: f32| PointerRay::new(v(x, y, 4.0), v(0.0, 0.0, -1.0));
    let mut pointer = CoupledPointer::new();
    pointer.begin(&mut world, down(1.8, 0.3), PointerSettings::default()).unwrap();
    let target = pointer.selection().map(|hit| hit.target);
    assert_eq!(target, Some(CoupledTarget::Node(2, 4)));
    pointer.move_to(down(1.8, 0.8)).unwrap();
    for _ in 0..60 {
        pointer.advance(&mut world, settings.dt).unwrap();
        world.advance(1).unwrap();
    }
    let dragged = ready(&mut world);
    assert!(dragged.soft[2].nodes[4].position[1] > 0.4);
    assert!(still(&dragged, 0));
    // Its surface is what a ray beside the nodes hits.
    let hit = world.pick(down(-1.4, 0.05), 0.02).unwrap().unwrap();
    assert_eq!(hit.target, CoupledTarget::Surface(0, 0));
}

#[test]
fn a_fast_ball_does_not_tunnel_through_a_mat() {
    let bullet = ball(0.2, v(0.03, 0.05, 1.4), 100.0);
    let case = Case {
        dt: 1.0 / 120.0,
        bodies: vec![BodyDesc { velocity: v(0.0, 0.0, -30.0), ..bullet }],
        soft: vec![mat(6, 0.3, v(-0.75, -0.75, 1.0), true)],
        ..Case::default()
    };
    // A quarter of a meter per step, through a surface without thickness.
    for steps in [2, 10] {
        let (worst, snapshot, _) = case.compare(steps);
        within(worst, [1.0e-3, 3.0e-2]);
        assert!(snapshot.rigid.state.bodies[0].position[2] > 0.9);
    }
    // Without the mat it is far below.
    let free = Case { soft: Vec::new(), ..case };
    let mut world = free.gpu().world;
    world.advance(10).unwrap();
    assert!(ready(&mut world).rigid.state.bodies[0].position[2] < -1.0);
}

fn pile([nx, ny, nz]: [u32; 3], base: Vec3) -> Vec<GrainDesc> {
    (0..nx * ny * nz)
        .map(|index| {
            let [x, y, z] = [index % nx, index / nx % ny, index / (nx * ny)];
            let radius = 0.05 + 0.005 * ((x + 2 * y + z) % 3) as f32;
            let [x, y, z] = [x, y, z].map(|i| i as f32);
            let offset = v(x * 0.115 + z * 0.02, y * 0.115 - z * 0.015, z * 0.112);
            grain(base + offset, radius)
        })
        .collect()
}

#[test]
fn grains_push_bodies_like_the_cpu_solver() {
    let plate = cube(v(0.5, 0.5, 0.3), v(0.0, 0.0, 0.4), 300.0);
    let case = Case {
        dt: 1.0 / 7680.0,
        bodies: vec![BodyDesc {
            rotation: Quat::from_xyzw(0.1, 0.0, 0.0, 1.0),
            velocity: v(0.0, 0.0, 1.0),
            ..plate
        }],
        grains: pile([3, 3, 2], v(-0.1, -0.12, 0.7)),
        ..Case::default()
    };
    let (worst, snapshot, _) = case.compare(1000);
    within(worst, [1.0e-3, 2.0e-2]);
    // The grains stopped a good part of its motion.
    let speed = snapshot.rigid.state.bodies[0].linear_velocity[2];
    let falling = 1.0 + case.gravity * case.dt * 1000.0;
    assert!(speed < falling - 0.05, "{speed} {falling}");
}

#[test]
fn grains_push_soft_surfaces_like_the_cpu_solver() {
    let mut cloth = mat(5, 0.2, v(-0.4, -0.4, 0.5), true);
    cloth.friction = 0.8;
    let case = Case {
        dt: 1.0 / 7680.0,
        gravity: 0.0,
        soft: vec![cloth],
        grains: pile([3, 3, 2], v(-0.12, -0.11, 0.57))
            .into_iter()
            .map(|grain| GrainDesc { velocity: v(0.2, 0.0, -0.8), ..grain })
            .collect(),
        ..Case::default()
    };
    let mut touched = 0;
    for steps in [200, 400, 1000] {
        let (worst, snapshot, cpu) = case.compare(steps);
        within(worst, [1.0e-4, 5.0e-3]);
        let grains = snapshot.grains.unwrap();
        assert_eq!(grains.contact_count as usize, cpu.world.grain_contacts().len());
        let partners = grains.contacts.iter().map(|contact| contact.partner);
        touched += partners.filter(|p| matches!(p, GrainPartner::Surface(_))).count();
    }
    assert!(touched >= 5, "{touched}");
}

#[test]
fn material_pushes_bodies_and_grains_like_the_cpu_solver() {
    let case = Case {
        dt: 1.0 / 960.0,
        bodies: vec![
            floor(),
            BodyDesc {
                angular_velocity: v(0.0, 0.0, 1.0),
                ..cube(v(0.5, 0.5, 0.3), v(0.0, 0.0, 0.8), 400.0)
            },
        ],
        grains: vec![GrainDesc { position: v(0.5, 0.1, 0.8), radius: 0.2, ..GrainDesc::default() }],
        points: block([6, 5, 4], v(-0.2, -0.2, 0.15), Vec3::ZERO),
        ..Case::default()
    };
    for steps in [200, 400] {
        let (worst, snapshot, _) = case.compare(steps);
        within(worst, [3.0e-3, 5.0e-2]);
        assert!(snapshot.material_contacts > 40);
    }
}

/// Step without gravity and return the largest drift of the momenta.
fn drift(case: &Case, rounds: u32, steps: u32) -> ([f32; 2], usize, u32, CoupledSnapshot) {
    let mut world = case.gpu().world;
    let before = momentum(case, &ready(&mut world));
    let (mut worst, mut surface, mut material) = ([0.0f32; 2], 0, 0);
    for _ in 0..rounds {
        world.advance(steps).unwrap();
        let snapshot = ready(&mut world);
        surface = surface.max(snapshot.surface_contacts.len());
        material = material.max(snapshot.material_contacts);
        let after = momentum(case, &snapshot);
        for k in 0..2 {
            worst[k] = worst[k].max((after[k] - before[k]).length());
        }
    }
    (worst, surface, material, ready(&mut world))
}

#[test]
fn bodies_and_a_soft_surface_conserve_momentum() {
    let mut cloth = mat(5, 0.2, v(-0.4, -0.4, 0.5), false);
    for (index, node) in cloth.nodes.iter_mut().enumerate() {
        node.mass = 0.5 + 0.1 * (index % 7) as f32;
    }
    let case = Case {
        gravity: 0.0,
        bodies: vec![
            BodyDesc {
                velocity: v(0.0, 0.2, 1.5),
                angular_velocity: v(1.0, 0.5, 0.0),
                ..cube(v(0.3, 0.3, 0.2), v(0.0, 0.0, 0.25), 300.0)
            },
            BodyDesc { velocity: v(0.0, 0.0, -1.0), ..ball(0.3, v(0.1, 0.1, 0.8), 300.0) },
            cube(Vec3::splat(0.2), v(-0.4, -0.4, 0.38), 300.0),
        ],
        soft: vec![cloth],
        attachments: vec![(0, 0, 2, v(0.0, 0.0, 0.12))],
        ..Case::default()
    };
    let ([linear, angular], surface, _, last) = drift(&case, 6, 10);
    assert!(surface >= 4, "{surface}");
    // The contacts carried much more than what got lost.
    let ball = &last.rigid.state.bodies[1];
    let carried = (ball.linear_velocity[2] + 1.0) * mass(&case.bodies[1]);
    assert!(carried > 2.0, "{carried}");
    assert!(linear < 0.02 * carried && angular < 0.02 * carried, "{linear} {angular} {carried}");
}

#[test]
fn grains_and_material_conserve_momentum_with_what_they_touch() {
    let plate = cube(v(0.3, 0.3, 0.2), v(0.0, 0.0, 0.8), 500.0);
    let case = Case {
        dt: 1.0 / 7680.0,
        gravity: 0.0,
        turns: 2,
        bodies: vec![BodyDesc { velocity: v(0.0, 0.2, 1.0), ..plate }],
        soft: vec![mat(5, 0.2, v(-0.4, -0.4, 0.4), false)],
        grains: vec![
            GrainDesc { velocity: v(0.0, 0.0, -1.5), ..grain(v(-0.25, 0.2, 0.5), 0.08) },
            GrainDesc { velocity: v(0.0, 0.3, 2.0), ..grain(v(0.05, 0.0, 0.6), 0.06) },
            GrainDesc { velocity: v(0.0, 0.0, 1.5), ..grain(v(0.3, 0.3, 0.9), 0.15) },
        ],
        points: block([7, 7, 4], v(-0.3, -0.3, 1.1), v(0.0, 0.0, -0.5)),
        ..Case::default()
    };
    let ([linear, _], _, material, last) = drift(&case, 6, 160);
    assert!(material > 10, "{material}");
    let plate = &last.rigid.state.bodies[0];
    let carried = (1.0 - plate.linear_velocity[2]) * mass(&case.bodies[0]);
    assert!(carried > 3.0, "{carried}");
    assert!(linear < 0.03 * carried, "{linear} {carried}");
}

#[test]
fn capsules_and_half_spaces_hold_soft_bodies_and_grains() {
    let mut cloth = mat(6, 0.2, v(-0.5, -0.5, 0.5), false);
    cloth.friction = 0.5;
    let grains = vec![grain(v(0.0, 0.0, 0.7), 0.08), grain(v(1.5, 0.0, 0.1), 0.08)];
    let case = Case { dt: 1.0 / 3840.0, soft: vec![cloth], grains, turns: 6, ..Case::default() };
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let mut bar = Collider::new(None, ColliderShape::Capsule { radius: 0.15, half_length: 0.6 });
    bar.center = [0.0, 0.0, 0.3];
    let mut ground = Collider::new(None, ColliderShape::HalfSpace);
    // Local Y points up.
    ground.orientation = [half, 0.0, 0.0, half];
    let build = |colliders: &[Collider]| {
        case.gpu_with(|scene| {
            // SAFETY of lifetimes: the scene only lives in this call.
            scene.rigid.colliders = Box::leak(colliders.to_vec().into_boxed_slice());
            scene.rigid.bodies = &[];
        })
        .unwrap()
        .world
    };
    let mut world = build(&[bar, ground]);
    for _ in 0..8 {
        world.advance(240).unwrap();
        let snapshot = ready(&mut world);
        for node in &snapshot.soft[0].nodes {
            let [x, y, z] = node.position;
            assert!(z > -2.0e-3, "{z}");
            let near = v(x, 0.0, z) - v(0.0, 0.0, 0.3);
            assert!(near.length() > 0.147 || y.abs() > 0.6, "{x} {y} {z}");
        }
    }
    let snapshot = ready(&mut world);
    let height = |x: f32| {
        let nodes = &snapshot.soft[0].nodes;
        nodes
            .iter()
            .filter(|n| (n.position[0].abs() - x).abs() < 0.1)
            .map(|n| n.position[2])
            .fold(0.0, f32::max)
    };
    assert!(height(0.1) > 0.35 && !snapshot.surface_contacts.is_empty());
    // One grain lies on the cloth, the other on the ground.
    let grains = &snapshot.grains.as_ref().unwrap().grains;
    assert!(grains[0].1.position.z > 0.45, "{:?}", grains[0].1.position);
    assert!((grains[1].1.position.z - 0.08).abs() < 2.0e-3);
}

fn positions(snapshot: &CoupledSnapshot) -> Vec<Vec3> {
    let bodies = snapshot.rigid.state.bodies.iter().map(|body| body.position.into());
    let nodes = snapshot.soft.iter().flat_map(|soft| &soft.nodes).map(|n| n.position.into());
    let grains = snapshot.grains.iter().flat_map(|grains| &grains.grains).map(|g| g.1.position);
    let points = snapshot.material.iter().flat_map(|m| &m.points).map(|point| point.position);
    bodies.chain(nodes).chain(grains).chain(points).collect()
}

#[test]
fn one_refused_part_rejects_the_step_in_every_part() {
    // The grain reaches the mat after some steps, and is too stiff for its nodes.
    let mut hard = grain(v(0.05, 0.02, 0.61), 0.1);
    hard.velocity = v(0.0, 0.0, -1.0);
    hard.density = 5000.0;
    hard.material.normal_stiffness = 4.0e5;
    let mut soft = mat(5, 0.2, v(-0.4, -0.4, 0.5), true);
    for node in soft.nodes.iter_mut().filter(|node| node.mass > 0.0) {
        node.mass = 0.02;
    }
    let case = Case {
        dt: 1.0 / 1920.0,
        turns: 4,
        bodies: vec![cube(Vec3::splat(0.2), v(0.0, 0.0, 2.0), 100.0)],
        soft: vec![soft],
        grains: vec![hard],
        points: block([3, 3, 3], v(-1.0, -1.0, 1.0), Vec3::ZERO),
        ..Case::default()
    };
    let mut world = case.gpu().world;
    world.advance(200).unwrap();
    let stopped = world.snapshot().unwrap();
    assert_eq!(stopped.status, WorldStatus::Rejected);
    assert_eq!(stopped.failure, Some(StepFailure::GrainStability));
    let steps = stopped.completed_steps;
    assert!((1..200).contains(&steps));
    // Every part is where the accepted steps alone lead.
    let mut same = case.gpu().world;
    same.advance(steps).unwrap();
    let same = ready(&mut same);
    assert_eq!(positions(&stopped), positions(&same));
    assert_eq!(stopped.rigid.state.completed_steps, steps);
    // Smaller steps pass, once the world resumes.
    world.resume().unwrap();
    let report = world.step(5).unwrap();
    assert!(report.subdivision_level > 0 && report.restarts > 0, "{report:?}");
    let after = ready(&mut world);
    assert_eq!(after.completed_steps, steps + (1 << report.subdivision_level));
}

#[test]
fn the_interface_limit_rejects_unfinished_coupling() {
    let mut case = contact_case();
    case.turns = 1;
    let mut loose = case.gpu().world;
    let mut residual = 0.0f32;
    for _ in 0..30 {
        loose.advance(1).unwrap();
        residual = residual.max(ready(&mut loose).interface_residual);
    }
    assert!(residual > 2.0e-4, "{residual}");
    case.residual_limit = 1.0e-4;
    let mut world = case.gpu().world;
    world.advance(30).unwrap();
    let snapshot = world.snapshot().unwrap();
    assert_eq!(snapshot.failure, Some(StepFailure::InterfaceResidual));
    case.turns = 24;
    let mut world = case.gpu().world;
    world.advance(30).unwrap();
    ready(&mut world);
}

#[test]
fn a_full_pair_list_rejects_the_step_and_reports_the_need() {
    let case = contact_case();
    let mut world = case.gpu_with(|scene| scene.surface_pair_capacity = 2).unwrap().world;
    world.advance(20).unwrap();
    let snapshot = world.snapshot().unwrap();
    assert_eq!(snapshot.failure, Some(StepFailure::CollisionSearch));
    let need = snapshot.surface_pairs as usize;
    assert!(need > 2);
    let mut world = case.gpu_with(|scene| scene.surface_pair_capacity = 256).unwrap().world;
    world.advance(20).unwrap();
    ready(&mut world);
}

#[test]
fn filters_and_modes_choose_what_touches() {
    let touches = |change: &dyn Fn(&mut Case)| {
        let mut case = contact_case();
        case.bodies.truncate(2);
        case.turns = 2;
        change(&mut case);
        let mut world = case.gpu().world;
        world.advance(20).unwrap();
        let contacts = ready(&mut world).surface_contacts;
        [0, 1].map(|body| contacts.iter().any(|contact| contact.collider == body))
    };
    let soft = |case: &mut Case, change: &dyn Fn(&mut SoftBodyDesc)| change(&mut case.soft[0]);
    assert_eq!(touches(&|_| {}), [true, true]);
    assert_eq!(
        touches(&|case| soft(case, &|s| s.collision = SoftCollision::FrictionalSpheres)),
        [true, false]
    );
    assert_eq!(touches(&|case| soft(case, &|s| s.collision = SoftCollision::Disabled)), [false; 2]);
    let deaf = CollisionFilter { mask: 0, ..CollisionFilter::default() };
    assert_eq!(touches(&|case| soft(case, &|s| s.filter = deaf)), [false; 2]);
}

#[test]
fn impulses_act_at_once_and_conserve_momentum() {
    let body = cube(v(0.2, 0.4, 0.6), v(0.3, 0.0, 1.0), 100.0);
    let case = Case { gravity: 0.0, bodies: vec![floor(), body], ..Case::default() };
    let mut world = case.gpu().world;
    let (linear, point) = (v(3.0, -1.0, 2.0), v(0.35, 0.1, 1.2));
    let impulse = Impulse {
        linear: linear.to_array(),
        point: ImpulsePoint::World(point.to_array()),
        ..Default::default()
    };
    world.apply_impulse(1, impulse).unwrap();
    assert!(matches!(world.apply_impulse(0, impulse), Err(Error::InvalidBody(0))));
    world.advance(1).unwrap();
    let after = momentum(&case, &ready(&mut world));
    assert!((after[0] - linear).length() < 1.0e-4);
    assert!((after[1] - point.cross(linear)).length() < 1.0e-3, "{}", after[1]);
}

#[test]
fn unsupported_scenes_are_refused() {
    let case = contact_case();
    let refused = |change: &dyn Fn(&mut CoupledScene<'_>)| case.gpu_with(change).is_err();
    assert!(!refused(&|_| {}));
    assert!(refused(&|scene| scene.coupling_iterations = 0));
    assert!(refused(&|scene| scene.max_interface_residual = f32::NAN));
    assert!(refused(&|scene| scene.rigid.max_step_halvings = 1));
    assert!(refused(&|scene| scene.ignored_colliders = &[7]));
    assert!(refused(&|scene| scene.surface_pair_capacity = usize::MAX));
    // Node 0 is pinned, and there is no node 36.
    for attachment in [(0, 0, 0, Vec3::ZERO), (0, 36, 0, Vec3::ZERO), (0, 14, 9, Vec3::ZERO)] {
        let bad = Case { attachments: vec![attachment], ..contact_case() };
        assert!(bad.gpu_with(|_| {}).is_err());
    }
}

/// Drag what is at `aim` sideways in both worlds and compare the way.
fn drag(case: &Case, aim: Vec3, steps: u32, limits: [f32; 2]) -> CoupledTarget {
    let (mut cpu, mut gpu) = (case.cpu(), case.gpu());
    let eye = v(0.2, -4.0, 1.5);
    let settings = PointerSettings { stiffness: 200.0, ..PointerSettings::default() };
    let press = PointerRay::new(eye, aim - eye);
    let pull = PointerRay::new(eye, aim + v(0.4, 0.0, 0.3) - eye);
    let mut slow = WorldPointer::new();
    let mut fast = CoupledPointer::new();
    slow.begin(&mut cpu.world, press, settings).unwrap();
    fast.begin(&mut gpu.world, press, settings).unwrap();
    let (a, b) = (*slow.selection().unwrap(), *fast.selection().unwrap());
    assert!((a.point - b.point).length() < 1.0e-4 && (a.local - b.local).length() < 1.0e-4);
    assert_eq!(a.target.is_movable(), b.target.is_movable());
    assert!(fast.is_holding() == slow.is_holding());
    let start = positions(&ready(&mut gpu.world));
    slow.move_to(pull).unwrap();
    fast.move_to(pull).unwrap();
    for _ in 0..steps {
        slow.advance(&mut cpu.world, case.dt).unwrap();
        cpu.world.step().unwrap();
        fast.advance(&mut gpu.world, case.dt).unwrap();
        gpu.world.advance(1).unwrap();
    }
    assert!((slow.target().unwrap() - fast.target().unwrap()).length() < 1.0e-5);
    let snapshot = ready(&mut gpu.world);
    let mut expected: Vec<Vec3> =
        cpu.bodies.iter().map(|id| cpu.world.body(*id).unwrap().position).collect();
    expected.extend(
        cpu.meshes.iter().flat_map(|id| cpu.world.mesh(*id).unwrap().nodes()).map(|n| n.position),
    );
    expected.extend(cpu.grains.iter().map(|id| cpu.world.grain(*id).unwrap().position));
    expected.extend(
        cpu.material.iter().flat_map(|id| cpu.world.mpm(*id).unwrap().points()).map(|p| p.position),
    );
    let now = positions(&snapshot);
    let largest = |a: &[Vec3], b: &[Vec3]| {
        a.iter().zip(b).map(|(a, b)| (*a - *b).length()).fold(0.0, f32::max)
    };
    let error = largest(&now, &expected);
    let way = largest(&now, &start);
    assert!(error < limits[0], "{:?} off by {error} after {way}", b.target);
    assert!(way > limits[1], "{:?} moved {way}", b.target);
    // Released, nothing pulls any more.
    fast.release(&mut gpu.world).unwrap();
    slow.release(&mut cpu.world);
    assert!(fast.selection().is_none() && !fast.is_holding());
    gpu.world.advance(4).unwrap();
    for _ in 0..4 {
        cpu.world.step().unwrap();
    }
    if let (CoupledTarget::Body(body), Some(id)) = (b.target, cpu.bodies.first()) {
        let state = ready(&mut gpu.world).rigid.state.bodies[body];
        let expected = cpu.world.body(*id).unwrap().velocity;
        assert!((expected - Vec3::from(state.linear_velocity)).length() < 0.02);
    }
    b.target
}

#[test]
fn the_pointer_drags_bodies_and_nodes_like_the_cpu_pointer() {
    let body = Case {
        gravity: 0.0,
        bodies: vec![cube(Vec3::splat(0.4), v(0.0, 0.0, 1.0), 60.0)],
        ..Case::default()
    };
    let target = drag(&body, v(0.1, -0.2, 1.1), 60, [2.0e-3, 0.1]);
    assert_eq!(target, CoupledTarget::Body(0));
    let mut soft = mat(4, 0.3, v(-0.45, -0.45, 1.0), false);
    soft.collision = SoftCollision::Disabled;
    let cloth = Case { gravity: 0.0, soft: vec![soft], turns: 1, ..Case::default() };
    let target = drag(&cloth, v(0.15, -0.45, 1.0), 60, [2.0e-3, 0.1]);
    assert_eq!(target, CoupledTarget::Node(0, 2));
}

#[test]
fn the_pointer_drags_grains_and_material_like_the_cpu_pointer() {
    let grains = Case {
        dt: 1.0 / 480.0,
        gravity: 0.0,
        grains: vec![GrainDesc { position: v(0.0, 0.0, 1.0), radius: 0.1, ..GrainDesc::default() }],
        ..Case::default()
    };
    let target = drag(&grains, v(0.02, -0.1, 1.03), 100, [1.0e-3, 0.1]);
    assert!(matches!(target, CoupledTarget::Grain(_)));
    let slime = Case {
        dt: 1.0 / 480.0,
        gravity: 0.0,
        points: block([5, 5, 4], v(-0.2, -0.2, 0.5), Vec3::ZERO),
        ..Case::default()
    };
    let target = drag(&slime, v(0.1, -0.2, 0.7), 100, [1.0e-3, 0.05]);
    assert!(matches!(target, CoupledTarget::Material(_)));
}

#[test]
fn picks_see_fixed_things_and_surfaces_in_front() {
    let case = contact_case();
    let mut world = case.gpu().world;
    let mut pick = |x: f32, y: f32| {
        let ray = PointerRay::new(v(x, y, 3.0), v(0.0, 0.0, -2.0));
        world.pick(ray, 0.02).unwrap().map(|hit| hit.target)
    };
    assert_eq!(pick(0.03, 0.05), Some(CoupledTarget::Body(0)));
    assert_eq!(pick(0.45, 0.45), Some(CoupledTarget::Node(0, 28)));
    assert_eq!(pick(0.75, 0.75), Some(CoupledTarget::FixedNode(0, 35)));
    // The kinematic ball is below the mat.
    assert!(matches!(pick(0.4, -0.35), Some(CoupledTarget::Surface(0, _))));
    assert_eq!(pick(2.0, 2.0), None);
    assert!(world.pick(PointerRay::new(Vec3::ZERO, Vec3::ZERO), 0.02).is_err());
}
