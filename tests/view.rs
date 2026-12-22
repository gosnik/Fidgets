//! Views without waiting against snapshots of the same state.

use std::{sync::OnceLock, time::Duration};

use fidgets_physics::{
    cpu::{LatticeShape, PointerRay, PointerSettings, Vec3},
    scene::{Scene, SceneConstraint},
    CordWorld, CoupledPointer, CoupledTarget, CoupledView, CoupledWorld, GpuContext, Impulse,
    RobotGpuContext, SceneWorld, SoftWorld, Viewable, Viewer,
};

fn context() -> &'static RobotGpuContext {
    static CONTEXT: OnceLock<RobotGpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        let base = pollster::block_on(GpuContext::request()).unwrap().0;
        pollster::block_on(RobotGpuContext::new(&base)).unwrap()
    })
}

fn base() -> &'static GpuContext {
    static CONTEXT: OnceLock<GpuContext> = OnceLock::new();
    CONTEXT.get_or_init(|| pollster::block_on(GpuContext::request()).unwrap().0)
}

fn recipe(name: &str) -> SceneWorld {
    let path = format!("{}/tests/reference/recipes/{name}.fscene", env!("CARGO_MANIFEST_DIR"));
    let scene = Scene::read(&std::fs::read_to_string(path).unwrap()).unwrap();
    SceneWorld::new(context(), &scene).unwrap()
}

/// The state after everything that was submitted.
fn latest<W: Viewable>(world: &W) -> W::View {
    let mut viewer = Viewer::new();
    for _ in 0..2000 {
        if let Some(view) = viewer.poll(world).unwrap() {
            return view;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("no view arrived");
}

fn assert_same(view: &CoupledView, world: &mut CoupledWorld) {
    let snapshot = world.snapshot().unwrap();
    assert_eq!(view.completed_steps, snapshot.completed_steps);
    assert_eq!(view.failure, snapshot.failure);
    assert_eq!(view.bodies.len(), snapshot.rigid.state.bodies.len());
    for (pose, body) in view.bodies.iter().zip(&snapshot.rigid.state.bodies) {
        assert_eq!((pose.position, pose.orientation), (body.position, body.orientation));
    }
    assert_eq!(view.soft.len(), snapshot.soft.len());
    for (nodes, soft) in view.soft.iter().zip(&snapshot.soft) {
        assert!(nodes.iter().map(|n| n.position).eq(soft.nodes.iter().map(|n| n.position)));
    }
    let grains = snapshot.grains.map_or(Vec::new(), |grains| grains.grains);
    assert!(view
        .grains
        .iter()
        .map(|g| (g.0, g.1.position))
        .eq(grains.iter().map(|g| (g.0, g.1.position))));
    let points = snapshot.material.map_or(Vec::new(), |material| material.points);
    assert!(view.material.iter().map(|p| p.position).eq(points.iter().map(|p| p.position)));
}

#[test]
fn views_show_the_accepted_state() {
    for (name, steps) in [("playground-gpu", 40), ("elastic-contact-tray", 30)] {
        let mut scene = recipe(name);
        let start = latest(&scene.world);
        scene.advance(steps).unwrap();
        let view = latest(&scene.world);
        assert_eq!((start.completed_steps, view.completed_steps), (0, steps), "{name}");
        assert_ne!(start.bodies, view.bodies, "{name}");
        assert_same(&view, &mut scene.world);
    }
    let mut lattice = SoftWorld::lattice(base(), LatticeShape::Cube).unwrap();
    let mut cord = CordWorld::new(base());
    lattice.advance(20).unwrap();
    cord.advance(20);
    assert_eq!(latest(&lattice).len(), lattice.snapshot().unwrap().nodes.len());
    let nodes = lattice.snapshot().unwrap().nodes;
    assert!(latest(&lattice).iter().map(|n| n.position).eq(nodes.iter().map(|n| n.position)));
    assert_eq!(latest(&cord).positions, cord.snapshot().unwrap().positions);
}

#[test]
fn later_views_follow_and_older_ones_are_skipped() {
    let mut scene = recipe("rigid-collision-board");
    let mut viewer = Viewer::new();
    let (mut last, mut seen, mut steps) = (0, 0, 0);
    // A busy GPU takes longer, but views keep coming while steps are added.
    while seen <= 20 {
        assert!(steps < 2000, "{seen} views up to step {last}");
        scene.advance(1).unwrap();
        steps += 1;
        if let Some(view) = viewer.poll(&scene.world).unwrap() {
            assert!(view.completed_steps > last && view.completed_steps <= steps);
            last = view.completed_steps;
            seen += 1;
        }
        std::thread::sleep(Duration::from_millis(3));
    }
    assert_eq!(latest(&scene.world).completed_steps, steps);
}

#[test]
fn picking_in_a_view_finds_what_the_gpu_finds() {
    for name in ["playground-gpu", "elastic-contact-tray", "granular-platform"] {
        let mut scene = recipe(name);
        scene.advance(10).unwrap();
        let view = latest(&scene.world);
        let mut kinds = std::collections::BTreeSet::new();
        let mut targets: Vec<Vec3> = view.bodies.iter().map(|b| b.position.into()).collect();
        targets.extend(view.soft.iter().flatten().map(|n| Vec3::from(n.position)));
        targets.extend(view.grains.iter().map(|g| g.1.position));
        targets.extend(view.material.iter().map(|p| p.position));
        for target in targets.iter().step_by(targets.len() / 24 + 1) {
            let ray =
                PointerRay::new(*target + Vec3::new(0.7, -1.1, 6.0), Vec3::new(-0.7, 1.1, -6.0));
            let host = scene.pick(&view, ray, 0.08).unwrap().unwrap();
            let device = scene.world.pick(ray, 0.08).unwrap().unwrap();
            assert_eq!(host.target, device.target, "{name}");
            assert!((host.point - device.point).length() < 2e-4, "{name}: {host:?} {device:?}");
            assert!((host.local - device.local).length() < 2e-4, "{name}: {host:?} {device:?}");
            kinds.insert(match host.target {
                CoupledTarget::Body(_) => 0,
                CoupledTarget::Grain(_) => 1,
                CoupledTarget::Material(_) => 2,
                CoupledTarget::Node(..) => 3,
                _ => 4,
            });
        }
        assert!(kinds.len() > 1, "{name}: only {kinds:?}");
    }
}

#[test]
fn a_press_in_a_view_drags_like_a_press_that_waits() {
    let mut ends = Vec::new();
    for waits in [false, true] {
        let mut scene = recipe("granular-platform");
        scene.advance(5).unwrap();
        let view = latest(&scene.world);
        let grain = view.grains[0].1.position;
        let ray = |x: f32| {
            PointerRay::new(grain + Vec3::new(0.0, 0.0, 5.0), Vec3::new(x / 5.0, 0.0, -1.0))
        };
        let settings = PointerSettings::default();
        let mut pointer = CoupledPointer::new();
        if waits {
            pointer.begin(&mut scene.world, ray(0.0), settings).unwrap();
        } else {
            let hit = scene.pick(&view, ray(0.0), settings.node_radius).unwrap();
            pointer.begin_in_view(&mut scene.world, &view, hit, ray(0.0), settings).unwrap();
        }
        assert!(pointer.is_holding());
        pointer.move_to(ray(0.4)).unwrap();
        for _ in 0..400 {
            pointer.advance(&mut scene.world, 0.001).unwrap();
            scene.advance(1).unwrap();
        }
        let end = latest(&scene.world).grains[0].1.position;
        assert!((end - grain).x > 0.05, "moved by {}", end - grain);
        ends.push(end);
    }
    assert!((ends[0] - ends[1]).length() < 1e-4, "{ends:?}");
}

/// The ball of the chain reaction hangs from one joint.
#[test]
fn a_released_joint_lets_go() {
    let path = format!(
        "{}/tests/reference/recipes/toy-chain-reaction-table.fscene",
        env!("CARGO_MANIFEST_DIR")
    );
    let scene = Scene::read(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ball = scene.bodies.len() - 1;
    let hung = |constraint: &SceneConstraint| matches!(constraint, SceneConstraint::Joint { a: None, b, .. } if *b as usize == ball);
    let trigger = scene.constraints.iter().position(hung).unwrap();
    let mut world = SceneWorld::new(context(), &scene).unwrap();
    let start = latest(&world.world).bodies[ball].position;
    world.advance(30).unwrap();
    let held = latest(&world.world).bodies[ball].position;
    assert!((held[2] - start[2]).abs() < 0.01, "{start:?} {held:?}");
    world.release_constraint(trigger).unwrap();
    world.advance(12).unwrap();
    // A tenth of a second of fall, before it reaches the ramp.
    let fallen = held[2] - latest(&world.world).bodies[ball].position[2];
    let gravity = -scene.world.gravity;
    let expected = 0.5 * gravity * 0.1 * 0.1;
    assert!((fallen - expected).abs() < 0.2 * expected, "{fallen} {expected}");
    assert!(world.release_constraint(scene.constraints.len()).is_err());
}

/// Every kind of scene, with and without the other parts.
#[test]
fn a_world_resumes_after_a_body_spins_too_fast() {
    for name in ["rigid-collision-board", "elastic-mechanism-board", "granular-platform"] {
        let mut scene = recipe(name);
        scene.advance(5).unwrap();
        let bodies = latest(&scene.world).bodies.len();
        let spin = |scene: &mut SceneWorld, angular| {
            let spin = Impulse { angular: [angular, 0.0, 0.0], ..Impulse::default() };
            let mut bodies = (0..bodies).rev();
            assert!(bodies.any(|body| scene.world.apply_impulse(body, spin).is_ok()));
        };
        for waits in [false, true] {
            let start = latest(&scene.world).completed_steps;
            spin(&mut scene, 1.0e4);
            scene.advance(3).unwrap();
            let failed = latest(&scene.world);
            assert!(failed.failure.is_some(), "{name}");
            assert_eq!(failed.completed_steps, start, "{name}");
            if waits {
                scene.resume().unwrap();
            } else {
                scene.resume_in_view(&failed).unwrap();
            }
            spin(&mut scene, -1.0e4);
            scene.advance(4).unwrap();
            let view = latest(&scene.world);
            assert_eq!((view.failure, view.completed_steps), (None, start + 4), "{name}");
        }
    }
}

#[test]
fn divided_steps_cover_the_same_time_and_get_past_a_rejection() {
    // The light ball starts above the platform and falls onto it.
    let ball = 2;
    let height = |level: u32| {
        let mut scene = recipe("elastic-mechanism-board");
        scene.advance_divided(6, level).unwrap();
        assert_eq!(scene.step_count().unwrap(), 6);
        let view = latest(&scene.world);
        assert_eq!((view.failure, view.completed_steps), (None, 6 << level));
        view.bodies[ball].position[2]
    };
    // Implicit steps fall by g t (t + dt) / 2, until the contact.
    let (time, start) = (6.0 / 120.0, 1.8);
    for level in [0, 1, 3] {
        let dt = 1.0 / 120.0 / (1 << level) as f32;
        let fallen = 0.5 * 4.0 * time * (time + dt);
        let error = height(level) - (start - fallen);
        assert!(error.abs() < 2.0e-4, "level {level}: {error}");
    }

    // 100 rad/s turn by more than half a radian per step, but not per half step.
    let mut scene = recipe("elastic-mechanism-board");
    let (radius, density) = (0.21f32, 2.0);
    let mass = density * 4.0 / 3.0 * std::f32::consts::PI * radius.powi(3);
    let angular = [0.0, 0.0, 100.0 * 0.4 * mass * radius * radius];
    scene.world.apply_impulse(ball, Impulse { angular, ..Impulse::default() }).unwrap();
    scene.advance(2).unwrap();
    let failed = latest(&scene.world);
    assert_eq!((failed.completed_steps, failed.failure.is_some()), (0, true));
    scene.resume_in_view(&failed).unwrap();
    scene.advance_divided(2, 1).unwrap();
    let view = latest(&scene.world);
    assert_eq!((view.failure, view.completed_steps), (None, 4));
    assert!(scene.advance_divided(1, 17).is_err());
}

#[test]
fn direct_dispatches_change_no_results() {
    let mut base = base().clone();
    base.set_direct_dispatches(true);
    let direct = pollster::block_on(RobotGpuContext::new(&base)).unwrap();
    for name in ["playground-gpu", "elastic-contact-tray", "granular-platform"] {
        let path = format!("{}/tests/reference/recipes/{name}.fscene", env!("CARGO_MANIFEST_DIR"));
        let scene = Scene::read(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut worlds = [context(), &direct].map(|c| SceneWorld::new(c, &scene).unwrap());
        worlds.iter_mut().for_each(|world| world.advance(60).unwrap());
        let [a, b] = worlds.map(|world| {
            let view = latest(&world.world);
            assert_eq!(view.completed_steps, 60, "{name}");
            let mut points: Vec<Vec3> = view.bodies.iter().map(|b| b.position.into()).collect();
            points.extend(view.soft.iter().flatten().map(|n| Vec3::from(n.position)));
            points.extend(view.grains.iter().map(|g| g.1.position));
            points.extend(view.material.iter().map(|p| p.position));
            points
        });
        assert_eq!(a, b, "{name}");
    }
}
