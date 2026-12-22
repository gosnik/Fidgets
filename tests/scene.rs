//! The scene format and the headless runner against the archived C++ ones.

use std::{fs, path::PathBuf, process::Command};

use fidgets_physics::{
    cpu::{BodyDesc, Motion, PointSpace, Quat, SoftCollision, Vec3},
    scene::{format_general, Scene, SceneConstraint, SceneImpulse},
};

fn root() -> PathBuf {
    env!("CARGO_MANIFEST_DIR").into()
}

/// Every scene, with the canonical text and final positions of the C++ runner.
fn scenes() -> Vec<(PathBuf, PathBuf)> {
    let mut paths: Vec<_> = fs::read_dir(root().join("archive/assets/scenes"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.push(root().join("tests/reference/everything.fscene"));
    assert_eq!(paths.len(), 6);
    let expected = root().join("tests/reference/scenes");
    paths.into_iter().map(|path| (path.clone(), expected.join(path.file_name().unwrap()))).collect()
}

fn run(arguments: &[&str]) -> Result<String, String> {
    let output = Command::new(env!("CARGO_BIN_EXE_scene_runner")).args(arguments).output().unwrap();
    if output.status.success() {
        Ok(String::from_utf8(output.stdout).unwrap())
    } else {
        Err(String::from_utf8(output.stderr).unwrap())
    }
}

#[test]
fn scenes_are_written_like_the_archived_writer() {
    for (path, expected) in scenes() {
        let expected = fs::read_to_string(expected).unwrap();
        let scene = Scene::read(&fs::read_to_string(&path).unwrap()).unwrap();
        let text = scene.write().unwrap();
        assert!(text == expected, "{path:?}");
        // Nothing gets lost on the way.
        assert_eq!(Scene::read(&text).unwrap(), scene);
        assert_eq!(run(&[path.to_str().unwrap(), "--canonical"]).unwrap(), text);
    }
}

/// Scenes that the archived app builds in code, as its writer saves them.
#[test]
fn recipes_of_the_archived_app_survive_a_round_trip() {
    let mut count = 0;
    for entry in fs::read_dir(root().join("tests/reference/recipes")).unwrap() {
        let path = entry.unwrap().path();
        let text = fs::read_to_string(&path).unwrap();
        assert!(Scene::read(&text).unwrap().write().unwrap() == text, "{path:?}");
        count += 1;
    }
    assert_eq!(count, 22);
}

#[test]
fn the_runner_ends_where_the_archived_one_does() {
    std::thread::scope(|scope| {
        for (path, expected) in scenes() {
            scope.spawn(move || {
                let expected = fs::read_to_string(expected.with_extension("json")).unwrap();
                assert!(expected.contains("\"steps\":600"));
                assert!(run(&[path.to_str().unwrap()]).unwrap() == expected, "{path:?}");
            });
        }
    });
}

#[test]
fn every_kind_of_entry_is_read() {
    let text = fs::read_to_string(root().join("tests/reference/everything.fscene")).unwrap();
    let scene = Scene::read(&text).unwrap();
    assert_eq!(scene.bodies[0].0, r#"a "floor" \ wall"#);
    assert_eq!(scene.bodies[1].0, "plain");
    assert_eq!(scene.bodies[0].1.filter.group, i32::MIN);
    assert_eq!(scene.bodies[5].1.motion, Motion::Kinematic);
    assert!(matches!(scene.constraints[1], SceneConstraint::Joint { a: Some(1), b: 2, .. }));
    assert!(matches!(scene.constraints[2], SceneConstraint::Joint { gear_ratio: 1.75, .. }));
    assert!(matches!(scene.constraints[4], SceneConstraint::Spring { rest_length: None, .. }));
    assert_eq!(scene.impulses[0].space, PointSpace::Local);
    assert_eq!(scene.impulses[1].step, u64::MAX);
    assert_eq!(scene.meshes[1].1.collision, SoftCollision::FrictionlessSpheres);
    assert_eq!(scene.meshes[0].1.edge_compliances.len(), 16);
    assert_eq!((scene.grains.len(), scene.velocities.len(), scene.attachments.len()), (2, 2, 1));
    assert_eq!(scene.world.grains.grains, 100);
}

const HEAD: &str = "world 0.01 12 -4 8 0.1";

#[test]
fn old_versions_keep_their_defaults() {
    let body = "bodies 1 body \"a\" 0 0 1 1 1 1 0.5 0 0 0 0 0 0 0 0 0 0 0 0 1";
    let rest = "constraints 0 impulses 1 impulse 0 3 1 0 0 0 0 0";
    let first = Scene::read(&format!("FIDGETS_SCENE 1 {HEAD} {body} {rest} end")).unwrap();
    // The first versions neither retried nor filtered.
    assert_eq!(first.world.max_step_halvings, 0);
    assert_eq!(first.bodies[0].1.filter, Default::default());
    assert_eq!((first.coupling_iterations, first.coupling_tolerance), (32, 1.0e-6));
    assert_eq!(first.impulses[0].space, PointSpace::World);
    let filter = "7 8 -9";
    let second = format!("FIDGETS_SCENE 2 {HEAD} {body} {filter} {rest} end");
    assert_eq!(Scene::read(&second).unwrap().bodies[0].1.filter.group, -9);
    let third = format!("FIDGETS_SCENE 3 {HEAD} 2 0.5 {body} {filter} {rest} end");
    let third = Scene::read(&third).unwrap();
    assert_eq!((third.world.max_step_halvings, third.world.max_interface_residual), (2, 0.5));
    // A first version with fields of a later one is refused.
    assert!(Scene::read(&format!("FIDGETS_SCENE 1 {HEAD} {body} {filter} {rest} end")).is_err());
}

#[test]
fn damaged_scenes_are_refused() {
    let text = fs::read_to_string(root().join("tests/reference/scenes/everything.fscene")).unwrap();
    assert!(Scene::read(&text).is_ok());
    // Any missing word shifts the rest, and any missing end is noticed.
    let words: Vec<_> = text.split_ascii_whitespace().collect();
    for end in (0..words.len()).step_by(37) {
        assert!(Scene::read(&words[..end].join(" ")).is_err(), "{end}");
    }
    let refused = |from: &str, to: &str| {
        assert!(text.contains(from), "{from}");
        assert!(Scene::read(&text.replacen(from, to, 1)).is_err(), "{from} -> {to}");
    };
    refused("FIDGETS_SCENE 9", "FIDGETS_SCENE 10");
    refused("FIDGETS_SCENE 9", "FIDGETS_SCENE 0");
    refused("bodies 8", "bodies 4097");
    refused("bodies 8", "bodies -1");
    refused("4294967295", "4294967296");
    refused("-2147483648", "-2147483649");
    refused("joint -1 2", "joint -2 2");
    refused("joint -1 2", "joint -1 8");
    refused("joint", "weld");
    refused("hard", "soft");
    refused("hard", "nan");
    refused(" local\n", " here\n");
    refused("impulse 1 3", "impulse 0 3");
    refused("impulse 1 3", "impulse 1 -3");
    refused("impulse 1 3", "impulse 1 18446744073709551616");
    refused("attachment 0 8", "attachment 0 9");
    refused("deformable \"cloth\" 4", "deformable \"cloth\" 3");
    refused("velocity 5", "velocity 1");
    refused("end\n", "end\nmore\n");
}

#[test]
fn invalid_scenes_are_not_written() {
    let body = ("a".to_owned(), BodyDesc::default());
    let mut scene = Scene { bodies: vec![body], ..Scene::default() };
    assert!(scene.write().is_ok());
    scene.impulses.push(SceneImpulse {
        body: 1,
        step: 0,
        impulse: Vec3::ONE,
        point: Vec3::ZERO,
        space: PointSpace::Local,
    });
    assert!(scene.write().is_err());
    scene.impulses.clear();
    scene.bodies[0].1.rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    assert!(scene.write().is_err());
    scene.bodies[0].1.rotation = Quat::IDENTITY;
    scene.bodies[0].0 = "a".repeat(257);
    assert!(scene.write().is_err());
}

#[test]
fn numbers_look_like_those_of_printf() {
    // From printf("%.17g") and printf("%.9g").
    for (value, digits, expected) in [
        (0.0, 17, "0"),
        (-0.0, 17, "-0"),
        (0.1, 17, "0.10000000000000001"),
        (f64::from(0.1f32), 17, "0.10000000149011612"),
        (1.0e-4, 17, "0.0001"),
        (f64::from(1.0e-5f32), 17, "9.9999997473787516e-06"),
        (1.0e16, 17, "10000000000000000"),
        (1.0e17, 17, "1e+17"),
        (f64::from(f32::MAX), 17, "3.4028234663852886e+38"),
        (999_999_999.6, 9, "1e+09"),
        (123.456_789_012, 9, "123.456789"),
    ] {
        assert_eq!(format_general(value, digits), expected);
    }
}

#[test]
fn the_runner_explains_failures() {
    assert!(run(&[]).unwrap_err().contains("Usage"));
    assert!(run(&["missing.fscene"]).is_err());
    let scene = root().join("archive/assets/scenes/mpm-translation.fscene");
    let scene = scene.to_str().unwrap();
    assert!(run(&[scene, "-1"]).is_err());
    assert!(run(&[scene, "100001"]).is_err());
    assert!(run(&[scene, "0"]).unwrap().contains("\"steps\":0,\"time\":0,"));
}
