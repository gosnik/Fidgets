//! The rigid toys against the archived app. `reference/toys.cpp` plays the
//! same script.

use std::collections::HashMap;

use fidgets_app::toy::{Rig, Toy};
use fidgets_physics::{
    cpu::{PointerRay, Vec3},
    scene::{Scene, SceneConstraint},
};

const RIGS: [(&str, Rig); 13] = [
    ("elastic-lattice", Rig::ElasticLattice),
    ("chain-curtain", Rig::ChainCurtain),
    ("spring-platform", Rig::SpringPlatform),
    ("collapsing-tower", Rig::CollapsingTower),
    ("folding-shapes", Rig::FoldingShapes),
    ("suspension-bridge", Rig::SuspensionBridge),
    ("ball-bowl-tray", Rig::BallBowlTray),
    ("pendulum-sculpture", Rig::PendulumSculpture),
    ("chain-reaction-table", Rig::ChainReactionTable),
    ("gear-board", Rig::GearBoard),
    ("shared-assemblies", Rig::SharedAssemblies),
    ("coupled-elastic", Rig::CoupledElastic),
    ("elastic-sling", Rig::ElasticSling),
];

type Reference = HashMap<(String, u32), Vec<Vec<f32>>>;

fn reference(text: &str) -> Reference {
    let mut found = Reference::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let words: Vec<_> = line.split(' ').collect();
        let count = words[2].parse().unwrap();
        let rows = lines.by_ref().take(count);
        let rows = rows.map(|row| row.split(' ').map(|x| x.parse().unwrap()).collect());
        found.insert((words[0].into(), words[1].parse().unwrap()), rows.collect());
    }
    found
}

fn compare(reference: &Reference, name: &str, frame: u32, toy: &Toy, limit: f32) {
    let expected = &reference[&(name.to_owned(), frame)];
    assert_eq!(expected.len(), toy.body_count(), "{name}");
    let mut worst = (0.0, 0);
    for (body, row) in expected.iter().enumerate() {
        let pose = toy.pose(body);
        let actual = pose.position.to_array().into_iter().chain(pose.rotation.to_array());
        for (a, b) in actual.zip(row) {
            if (a - b).abs() > worst.0 {
                worst = ((a - b).abs(), body);
            }
        }
    }
    println!("{name} at {frame}: {worst:?}");
    assert!(worst.0 <= limit, "{name} at {frame}: body {} is off by {}", worst.1, worst.0);
}

fn play_all(text: &str, box3d: bool, limit: f32) {
    let reference = reference(text);
    for (name, rig) in RIGS {
        let mut toy = Toy::new(rig);
        #[cfg(feature = "box3d")]
        toy.set_box3d(box3d);
        // The archived app can't play these in Box3D either.
        if box3d && reference[&(name.to_owned(), 0)].is_empty() {
            assert!(toy.fault.as_ref().is_some_and(|fault| fault.starts_with("Box3D")), "{name}");
            continue;
        }
        let origin = Vec3::new(0.4, -9.0, 3.0);
        let mut direction = Vec3::ZERO;
        for frame in 0..150 {
            if [0, 40, 80].contains(&frame) {
                compare(&reference, name, frame, &toy, limit);
            }
            if rig == Rig::GearBoard && [50, 90].contains(&frame) {
                toy.toggle_gears();
            }
            match frame {
                5 => toy.nudge(),
                20 => toy.set_tilt(0.25, -0.15),
                30 => toy.drop_ball(5.0),
                45 => toy.drop_block(),
                60 => {
                    let first = (0..toy.body_count()).find(|body| !toy.solid(*body).2).unwrap();
                    direction = toy.pose(first).position - origin;
                    toy.grab(PointerRay::new(origin, direction));
                }
                61..110 => {
                    let t = (frame - 60) as f32;
                    let shift = Vec3::new(0.02 * t, 0.0, 0.03 * t);
                    toy.move_grab(PointerRay::new(origin, direction + shift));
                }
                110 => {
                    toy.release();
                    toy.friction = 0.2;
                    toy.iterations = 20;
                }
                _ => {}
            }
            toy.advance(1.0 / 120.0, false);
            assert_eq!(toy.fault, None, "{name}");
        }
        compare(&reference, name, 150, &toy, limit);
    }
}

#[test]
fn toys_play_like_the_archived_app() {
    play_all(include_str!("reference/toys.txt"), false, 1e-4);
}

#[cfg(feature = "box3d")]
#[test]
fn toys_play_in_box3d_like_the_archived_app() {
    // The table starts one rounding error away, which its collisions magnify.
    play_all(include_str!("reference/box3d.txt"), true, 1e-3);
}

#[test]
fn the_playground_plays_like_the_archived_app() {
    let mut toy = Toy::new(Rig::Playground);
    for frame in 0..120 {
        if frame == 10 {
            toy.nudge();
        }
        toy.advance(0.001, false);
    }
    assert_eq!(toy.fault, None);
    compare(&reference(include_str!("reference/toys.txt")), "playground", 120, &toy, 1e-4);
}

/// Toys that the scene format can hold are the archived ones.
#[test]
fn scenes_match_the_archived_export() {
    let names = RIGS[..11].iter().map(|(name, rig)| (format!("toy-{name}"), *rig));
    for (name, rig) in names.chain([("playground".to_owned(), Rig::Playground)]) {
        let path =
            format!("{}/../tests/reference/recipes/{name}.fscene", env!("CARGO_MANIFEST_DIR"));
        let expected = Scene::read(&std::fs::read_to_string(path).unwrap()).unwrap();
        let scene = Toy::new(rig).scene().unwrap();
        assert_eq!(scene.world, expected.world, "{name}");
        assert_eq!(scene.bodies.len(), expected.bodies.len(), "{name}");
        for (index, (a, b)) in scene.bodies.iter().zip(&expected.bodies).enumerate() {
            let near = |a: Vec3, b: Vec3| (a - b).length() < 2e-6 * (1.0 + b.length());
            let (a, b) = (&a.1, &b.1);
            assert!(
                near(a.position, b.position) && near(a.size, b.size),
                "{name} {index}\n{a:?}\n{b:?}"
            );
            assert!(near(a.velocity, b.velocity) && a.rotation.dot(b.rotation).abs() > 0.999_999);
            assert!((a.density - b.density).abs() < 1e-5 * b.density, "{name} {index}");
            assert_eq!(
                (a.motion, a.shape, a.filter, a.friction),
                (b.motion, b.shape, b.filter, b.friction)
            );
        }
        assert_eq!(scene.constraints.len(), expected.constraints.len(), "{name}");
        for (a, b) in scene.constraints.iter().zip(&expected.constraints) {
            assert_eq!(ends(a), ends(b), "{name}\n{a:?}\n{b:?}");
            for (a, b) in values(a).into_iter().zip(values(b)) {
                assert!(a == b || (a - b).abs() < 3e-6 * (1.0 + b.abs()), "{name}: {a} {b}");
            }
        }
        assert_eq!(scene.grains.len(), expected.grains.len());
        for (a, b) in scene.grains.iter().zip(&expected.grains) {
            assert!((a.1.position - b.1.position).length() < 1e-5 && a.1.material == b.1.material);
        }
        assert_eq!(scene.materials.len(), expected.materials.len());
        for (a, b) in scene.materials.iter().zip(&expected.materials) {
            assert_eq!((a.grid.size, a.points.len()), (b.grid.size, b.points.len()));
            assert!(a.points.iter().zip(&b.points).all(|(a, b)| {
                (a.position - b.position).length() < 1e-5 && a.material == b.material
            }));
        }
    }
}

fn ends(constraint: &SceneConstraint) -> (bool, Option<u32>, u32) {
    match *constraint {
        SceneConstraint::Joint { a, b, .. } => (false, a, b),
        SceneConstraint::Spring { a, b, .. } => (true, a, b),
    }
}

fn values(constraint: &SceneConstraint) -> Vec<f32> {
    match *constraint {
        SceneConstraint::Joint {
            anchor_a,
            anchor_b,
            linear_stiffness,
            angular_stiffness,
            gear_ratio,
            ..
        } => {
            let anchors = [anchor_a.to_array(), anchor_b.to_array()].concat();
            [anchors, vec![linear_stiffness, angular_stiffness, gear_ratio]].concat()
        }
        SceneConstraint::Spring {
            anchor_a,
            anchor_b,
            stiffness,
            rest_length,
            shear_stiffness,
            damping,
            ..
        } => {
            let anchors = [anchor_a.to_array(), anchor_b.to_array()].concat();
            [anchors, vec![stiffness, rest_length.unwrap(), shear_stiffness, damping]].concat()
        }
    }
}
